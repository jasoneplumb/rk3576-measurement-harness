#!/usr/bin/env python3
"""MobileNetV2 ImageNetV2 evaluation (issue #38): the fixed 1000-image subset
(scripts/mobilenetv2_corpus.py) through one model, host fp32 vs board fp16/int8,
with a per-image contract.

Reuses, rather than reimplements, the measurement loop and the statistics that
KWS Stage 2 pre-registered, so the two workloads are compared on identical
rules: `corpus_eval.run_corpus` (copy -> synchronous call -> argmax, timed by
benchmark.timed_iteration), `wilson_interval`, `mcnemar_exact`, `accuracy`,
`paired` and `clip_tolerance`. What is NOT reused is the KWS corpus I/O (a
precomputed MFCC array), its softmax contract P, and 1000-class confusion
matrices, which are unwieldy and not pre-registered here.

  --mode host      rkbase: ORT fp32 over the subset -> per-image references
  --mode contract  rkbase-convert: the rk3576 simulator, fp16 and int8, over
                   the subset; per-image atol from the simulator's own
                   deviation, the simulator-predicted top-1 for each, and every
                   measured artifact pinned. Written before any board call.
  --mode run       ORT (rkbase) or RKNNLite (board): the subset through one
                   model, `passes` times. Raw rows only.
  --mode analyze   rkbase: top-1 with Wilson intervals, fp16 vs int8 by exact
                   McNemar, host-vs-board agreement, the per-image contract,
                   and latency (secondary).

`inference_us` is synchronous call wall time, never accelerator execution time.
"""
import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import (OrtBackend, RknnBackend, git_provenance, host_provenance, loadavg,
                       percentiles, resolved_packages, sha)
from corpus_eval import (accuracy, clip_tolerance, contract_l, mcnemar_exact, paired, per_clip,
                         proportion, run_corpus, wilson_interval)

CORPUS = Path('artifacts/imagenetv2')
EVAL_NPY = CORPUS / 'eval_inputs.npy'
EVAL_CSV = CORPUS / 'eval_images.csv'
MANIFEST = CORPUS / 'imagenetv2_manifest.json'
HOST_LOGITS = CORPUS / 'host_logits.npy'
SIM_FP16 = CORPUS / 'simulator_fp16_logits.npy'
SIM_I8 = CORPUS / 'simulator_i8_logits.npy'
CONTRACT = Path('artifacts/mobilenetv2_contract.json')
ONNX = Path('artifacts/mobilenetv2-12.onnx')
FP16_RKNN = Path('artifacts/mobilenetv2_rk3576.rknn')
I8_RKNN = Path('artifacts/mobilenetv2_i8_rk3576.rknn')
CAL_DATASET = CORPUS / 'calibration_dataset.txt'
ROWS, RUN = 'rows.jsonl', 'run.json'
INPUT_SHAPE = (3, 224, 224)

# --- registered constants (docs/preregistration-mobilenetv2.md) --------------
# P1 (the golden single-image contract) is evaluated from the board benchmark
# summary, not here; this analyzer decides P2-P5 over the corpus.
HOST_REFERENCE_ACCURACY = 0.531   # measured host fp32 top-1, disclosed in the pre-registration
P2_MIN_AGREEMENT = 0.99           # board fp16 top-1 vs host fp32 reference top-1
P3_MAX_ACCURACY_DELTA = 0.02      # |board fp16 accuracy - host fp32 accuracy|
P4_ALPHA = 0.05                   # exact two-sided McNemar, fp16 vs int8 correctness
P5_MIN_CONTRACT = 0.99            # per-image atol contract, every call of the image


def load_inputs(path=EVAL_NPY):
    x = np.load(path, allow_pickle=False, mmap_mode='r')
    if x.ndim != 4 or tuple(x.shape[1:]) != INPUT_SHAPE:
        raise SystemExit(f'FAIL: {path} has shape {x.shape}, expected (n, 3, 224, 224)')
    return x


def labels(path=EVAL_CSV):
    with open(path, newline='') as f:
        return [int(r['class']) for r in csv.DictReader(f)]


def top1(v):
    return int(np.argmax(np.asarray(v, np.float32).reshape(-1)))


def meta_block(extra):
    return {'utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': sha(__file__),
            'corpus_manifest_sha256': sha(MANIFEST), 'eval_npy_sha256': sha(EVAL_NPY),
            'eval_csv_sha256': sha(EVAL_CSV), 'numpy_version': np.__version__,
            **git_provenance(), 'container_image': os.environ.get('CONTAINER_IMAGE'),
            'container_image_id': os.environ.get('CONTAINER_IMAGE_ID') or None, **extra}


def host(_a):
    x = load_inputs()
    backend = OrtBackend(str(ONNX))
    try:
        out = np.stack([np.asarray(backend.infer(x[i:i + 1]), np.float32).reshape(-1)
                        for i in range(len(x))])
    finally:
        backend.close()
    np.save(HOST_LOGITS, out)
    y = labels()
    pred = [top1(v) for v in out]
    k = sum(int(p == t) for p, t in zip(pred, y))
    print(json.dumps({'images': len(x), 'host_logits_sha256': sha(HOST_LOGITS),
                      'top1_correct': k, 'top1_accuracy': proportion(k, len(x)),
                      'wilson95': wilson_interval(k, len(x))}, indent=2))


def contract(_a):
    from simulator_tolerance import rk3576_simulator
    x = load_inputs()
    ref = np.load(HOST_LOGITS, allow_pickle=False)
    if ref.shape[0] != x.shape[0]:
        raise SystemExit(f'FAIL: {ref.shape[0]} references for {x.shape[0]} images; rerun --mode host')
    sims = {}
    for name, dataset, out_path in (('fp16', None, SIM_FP16),
                                    ('i8', str(CAL_DATASET), SIM_I8)):
        with rk3576_simulator(str(ONNX), dataset=dataset) as infer:
            sims[name] = np.stack([np.asarray(infer(np.ascontiguousarray(x[i:i + 1])),
                                              np.float32).reshape(-1) for i in range(len(x))])
        np.save(out_path, sims[name])

    y = labels()
    per_image = []
    for i in range(len(x)):
        basis = clip_tolerance(sims['fp16'][i], ref[i])
        per_image.append({'index': i, 'class': y[i], 'atol': basis['atol'],
                          'simulator_max_abs_deviation': basis['simulator_max_abs_deviation'],
                          'fp16_top1': top1(sims['fp16'][i]), 'i8_top1': top1(sims['i8'][i]),
                          'reference_top1': top1(ref[i])})
    doc = meta_block({
        'contract': 'per-image: ORT fp32 reference; the rk3576 fp16 simulator deviation sets that '
                    'image\'s atol (scale, not a bound); rtol 0. The int8 simulator top-1 is '
                    'recorded for the fp16-vs-int8 comparison, not held to atol.',
        'artifacts': {p.name: {'path': str(p), 'sha256': sha(p)}
                      for p in (ONNX, FP16_RKNN, I8_RKNN, EVAL_NPY, HOST_LOGITS, SIM_FP16, SIM_I8)
                      if p.exists()},
        'calibration_dataset_sha256': sha(CAL_DATASET),
        # Unitless (logit units), so NOT benchmark.percentiles, whose keys carry a
        # _us suffix. Same explicit shape KWS Stage 2's contract uses.
        'atol_summary': {'min': min(r['atol'] for r in per_image),
                         'max': max(r['atol'] for r in per_image),
                         'median': float(np.median([r['atol'] for r in per_image]))},
        'simulator_top1_vs_reference': {
            'fp16': accuracy([r['reference_top1'] for r in per_image],
                             [r['fp16_top1'] for r in per_image]),
            'i8': accuracy([r['reference_top1'] for r in per_image],
                           [r['i8_top1'] for r in per_image])},
        'per_image': per_image})
    CONTRACT.write_text(json.dumps(doc, indent=2) + '\n')
    print(json.dumps({k: doc[k] for k in ('atol_summary', 'simulator_top1_vs_reference')}, indent=2))


def run(a):
    x = load_inputs()
    backend = (OrtBackend(a.model) if a.backend == 'ort'
               else RknnBackend(a.model, a.core_mask))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    load_pre, start = loadavg(), datetime.now(timezone.utc).isoformat()
    try:
        rows = run_corpus(backend, x, a.passes, a.warmup)
    finally:
        backend.close()
    meta = meta_block({
        'utc_start': start, 'utc_end': datetime.now(timezone.utc).isoformat(),
        'backend': a.backend, 'runtime': backend.runtime,
        'runtime_version': backend.runtime_version,
        'runtime_library': getattr(backend, 'runtime_library', None),
        'npu_core_mask_requested': getattr(backend, 'core_mask_requested', None),
        'npu_core_mask_accepted': None,   # not exposed by RKNNLite
        'model_file': a.model, 'model_sha256': sha(a.model), 'images': int(len(x)),
        'passes': a.passes, 'warmup_per_pass': a.warmup, 'rows': len(rows),
        'clock': 'time.perf_counter_ns',
        'timing': 'corpus_eval.run_corpus via benchmark.timed_iteration; inference_us is '
                  'synchronous call wall time, not accelerator time',
        'resolved_packages': resolved_packages(), 'host': host_provenance(),
        'loadavg_pre': load_pre, 'loadavg_post': loadavg()})
    (out / ROWS).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / RUN).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({k: meta[k] for k in
                      ('model_sha256', 'eval_npy_sha256', 'rows', 'runtime_library')}, indent=2))


def load_run(d):
    d = Path(d)
    meta = json.loads((d / RUN).read_text())
    rows = [json.loads(l) for l in (d / ROWS).read_text().splitlines() if l.strip()]
    if len(rows) != meta['passes'] * meta['images']:
        raise SystemExit(f'FAIL: {d}: {len(rows)} rows, expected '
                         f'{meta["passes"]} x {meta["images"]}')
    calls = np.zeros((meta['passes'], meta['images'], len(rows[0]['output'])), np.float32)
    for r in rows:
        calls[r['pass'], r['index']] = r['output']
    return meta, rows, calls


def variant(dirs, expected_sha=None):
    """Pooled per-image top-1 over one model's runs; a disagreement between
    passes is recorded rather than averaged away.

    `expected_sha` is the model SHA256 the pre-registration pinned for this
    arm. RKNN exports are not byte-reproducible, so agreement among the run
    directories is not enough: a stale rebuild or a mislabeled result
    directory would otherwise be analyzed as the registered model.
    """
    metas, all_calls, lat = [], [], []
    for d in dirs:
        meta, rows, calls = load_run(d)
        metas.append(meta)
        all_calls.append(calls)
        lat += [r['inference_us'] for r in rows]
    shas = {m['model_sha256'] for m in metas}
    if len(shas) != 1:
        raise SystemExit(f'FAIL: runs mix model SHAs: {shas}')
    if expected_sha and shas != {expected_sha}:
        raise SystemExit(f'FAIL: {[str(d) for d in dirs]} ran model {shas.pop()}, '
                         f'not the registered {expected_sha}')
    calls = np.concatenate(all_calls, axis=0)
    per_pass_top1 = [[top1(v) for v in call] for call in calls]
    stable = [len({p[i] for p in per_pass_top1}) == 1 for i in range(calls.shape[1])]
    return {'dirs': [str(d) for d in dirs], 'model_sha256': shas.pop(),
            'passes': int(calls.shape[0]), 'top1': per_pass_top1[0],
            'top1_stable_across_passes': int(sum(stable)),
            'runtime_library': metas[0].get('runtime_library'),
            'latency_us': percentiles(lat)}, calls


def analyze(a):
    y = labels()
    ref = np.load(HOST_LOGITS, allow_pickle=False)
    ref_top1 = [top1(v) for v in ref]
    out = meta_block({'images': len(y), 'host_reference_top1': accuracy(y, ref_top1)})
    if CONTRACT.exists():
        out['contract_artifacts_verified'] = check_contract_artifacts(
            json.loads(CONTRACT.read_text()))

    doc = json.loads(CONTRACT.read_text()) if CONTRACT.exists() else {}
    registered = {name: doc.get('artifacts', {}).get(art.name, {}).get('sha256')
                  for name, art in (('fp16', FP16_RKNN), ('i8', I8_RKNN), ('host', ONNX))}
    out['registered_model_sha256'] = registered

    variants = {}
    for name, dirs in (('fp16', a.fp16), ('i8', a.i8), ('host', a.host)):
        if dirs:
            v, calls = variant([Path(d) for d in dirs], registered.get(name))
            v['top1_accuracy'] = accuracy(y, v['top1'])
            k = sum(int(p == t) for p, t in zip(v['top1'], y))
            v['wilson95'] = wilson_interval(k, len(y))
            if name != 'host':
                v['vs_host_reference'] = paired(y, ref_top1, v['top1'])
            # The per-image atols come from the FP16 simulator's deviation, so
            # they bound fp16 only. contract() says int8 is "recorded ... not
            # held to atol", and scoring int8 against them would write a
            # number that tests nothing and invites misreading later.
            if name == 'fp16' and doc:
                atols = [r['atol'] for r in doc['per_image']]
                # An image passes only if every pass of it passes.
                ev = per_clip(list(calls), lambda j, o: contract_l(o, ref[j], atols[j]))
                v['contract_l'] = {'passed': sum(1 for r in ev if r['pass']), 'of': len(ev)}
            elif name == 'i8':
                v['contract_l'] = None
                v['contract_l_note'] = ('not applicable: the registered atols are the fp16 '
                                        'simulator deviation and do not bound int8')
            variants[name] = v
    out['variants'] = variants

    if 'fp16' in variants and 'i8' in variants:
        f, i = variants['fp16']['top1'], variants['i8']['top1']
        b = sum(1 for n in range(len(y)) if f[n] == y[n] and i[n] != y[n])
        c = sum(1 for n in range(len(y)) if f[n] != y[n] and i[n] == y[n])
        out['fp16_vs_i8'] = {'fp16_only_correct': b, 'i8_only_correct': c,
                             'mcnemar_exact_p': mcnemar_exact(b, c),
                             'label': 'exact two-sided McNemar on the paired per-image top-1, '
                                      'as KWS Stage 2'}
    out['predictions'] = predictions(out, len(y))
    out['rules'] = {'host_reference_accuracy': HOST_REFERENCE_ACCURACY,
                    'p2_min_agreement': P2_MIN_AGREEMENT,
                    'p3_max_accuracy_delta': P3_MAX_ACCURACY_DELTA,
                    'p4_alpha': P4_ALPHA, 'p5_min_contract': P5_MIN_CONTRACT}
    Path(a.out).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'images': out['images'],
                      'accuracy': {k: v['top1_accuracy'] for k, v in variants.items()},
                      'predictions': out['predictions'],
                      **({'fp16_vs_i8': out['fp16_vs_i8']} if 'fp16_vs_i8' in out else {})},
                     indent=2))


def digest_or_none(path):
    """SHA256, or None when the artifact is not there to be hashed."""
    try:
        return sha(path)
    except OSError:
        return None


def stale_digests(expected, digest=digest_or_none):
    """Pure: {path: registered sha} -> the entries that no longer match.

    A file that cannot be read counts as stale. An artifact we are unable to
    verify is not a passing one, and it must produce the same explanatory
    failure as a mismatch rather than a traceback.
    """
    out = {}
    for path, want in expected.items():
        if not want:
            continue
        now = digest(path)
        if now != want:
            out[str(path)] = {'registered': want, 'now': now or 'missing'}
    return out


def check_contract_artifacts(doc, digest=digest_or_none):
    """Refuse to apply a contract that was registered against other artifacts.

    The per-image atols are only meaningful for the exact corpus and host
    references they were derived from, so a corpus or reference regeneration
    after the contract was written must fail loudly here rather than silently
    misapply someone else's tolerances.
    """
    expected = {EVAL_NPY: doc.get('eval_npy_sha256'), EVAL_CSV: doc.get('eval_csv_sha256'),
                MANIFEST: doc.get('corpus_manifest_sha256'),
                HOST_LOGITS: doc.get('artifacts', {}).get(HOST_LOGITS.name, {}).get('sha256')}
    stale = stale_digests(expected, digest)
    if stale:
        raise SystemExit('FAIL: artifacts differ from those '
                         f'{CONTRACT} was registered against; regenerate the contract: '
                         + json.dumps(stale, indent=2))
    return {str(p): v for p, v in expected.items() if v}


def predictions(out, n):
    """The registered P2-P5 rules. Missing evidence is a FAIL, never a pass by
    default: an absent arm cannot demonstrate anything."""
    v = out.get('variants', {})
    fp16, i8 = v.get('fp16'), v.get('i8')
    res = {}

    agree = fp16 and fp16.get('vs_host_reference', {}).get('top1_agreement', {}).get('rate')
    res['P2_fp16_matches_host'] = {
        'rule': f'board fp16 top-1 == host fp32 reference top-1 on >= {P2_MIN_AGREEMENT:.0%}',
        'value': agree,
        'result': 'PASS' if agree is not None and agree >= P2_MIN_AGREEMENT else 'FAIL'}

    acc = fp16 and fp16.get('top1_accuracy', {}).get('rate')
    delta = None if acc is None else abs(acc - HOST_REFERENCE_ACCURACY)
    res['P3_fp16_accuracy_tracks_host'] = {
        'rule': f'|board fp16 accuracy - {HOST_REFERENCE_ACCURACY}| <= {P3_MAX_ACCURACY_DELTA}',
        'value': delta,
        'result': 'PASS' if delta is not None and delta <= P3_MAX_ACCURACY_DELTA else 'FAIL'}

    mc = out.get('fp16_vs_i8')
    worse = mc and mc['fp16_only_correct'] > mc['i8_only_correct']
    res['P4_int8_costs_accuracy'] = {
        'rule': f'exact two-sided McNemar p < {P4_ALPHA} with int8 the worse arm',
        'value': None if not mc else {'p': mc['mcnemar_exact_p'],
                                      'fp16_only_correct': mc['fp16_only_correct'],
                                      'i8_only_correct': mc['i8_only_correct']},
        'result': 'PASS' if mc and worse and mc['mcnemar_exact_p'] < P4_ALPHA else 'FAIL'}

    cl = fp16 and fp16.get('contract_l')
    rate = None if not cl or not cl['of'] else cl['passed'] / cl['of']
    res['P5_per_image_contract'] = {
        'rule': f'board fp16 within each image\'s registered atol on >= {P5_MIN_CONTRACT:.0%}, '
                'every call',
        'value': rate,
        'result': 'PASS' if rate is not None and rate >= P5_MIN_CONTRACT else 'FAIL'}

    res['all_resolved'] = all(r['result'] == 'PASS' for k, r in res.items() if k.startswith('P'))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--mode', required=True, choices=('host', 'contract', 'run', 'analyze'))
    p.add_argument('--backend', default='ort', choices=('ort', 'rknn'))
    p.add_argument('--model', default=str(ONNX))
    p.add_argument('--core-mask', default='0')
    p.add_argument('--passes', type=int, default=1)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--out', default='results_mobilenetv2_analysis.json')
    p.add_argument('--fp16', nargs='*', default=[])
    p.add_argument('--i8', nargs='*', default=[])
    p.add_argument('--host', nargs='*', default=[])
    a = p.parse_args()
    {'host': host, 'contract': contract, 'run': run, 'analyze': analyze}[a.mode](a)


if __name__ == '__main__':
    main()
