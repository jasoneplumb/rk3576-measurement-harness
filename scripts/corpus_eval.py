#!/usr/bin/env python3
"""KWS Stage 2 corpus evaluation (issue #3): the DS-CNN over the fixed kws01
corpus (scripts/kws_corpus.py), host fp32 vs board, with per-clip contracts.

  --mode run       ORT (rkbase) or RKNNLite (board): every corpus clip through
                   one model, `passes` times. Writes raw rows only (output
                   vector, top-1, benchmark.timed_iteration wall times) plus
                   provenance; no statistic is computed where it is measured.
  --mode host      rkbase: `run` for the fp32 logits and softmax ONNX models,
                   then stores their outputs as the per-clip references.
  --mode contract  rkbase-convert: the rk3576 simulator over the corpus. Applies
                   Stage 1's contract L derivation per clip (atol_i), records the
                   simulator-predicted fp16 and int8 top-1, and pins every
                   measured artifact. Written before any Stage 2 board call.
  --mode analyze   rkbase: every statistic from the raw rows. Accuracy with
                   Wilson intervals, paired host/board agreement (exact
                   McNemar), per-class confusion, contracts L and P per clip,
                   and latency (secondary).

Board copies of prepare_kws.py, fp16_output_stage.py, and this file are needed
next to benchmark.py and probe_output.py.
"""
import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import (OrtBackend, RknnBackend, evaluate, git_provenance, host_provenance, loadavg,
                       percentiles, resolved_packages, sha, timed_iteration)
from fp16_output_stage import (FP16_MIN_NORMAL, check_fp16_softmax, fp16_rounding_floor, fp16_softmax_bound,
                               fp16_ulp, softmax)
from prepare_kws import LABELS
from simulator_tolerance import MAX_FRACTION_OF_PEAK, choose_atol

Z95 = 1.959963984540054   # two-sided 95% standard-normal quantile
FEATURES = Path('artifacts/kws_corpus/test_features.npy')
CLIPS = Path('artifacts/kws_corpus/test_clips.csv')
CORPUS_MANIFEST = Path('artifacts/kws_corpus/kws_corpus_manifest.json')
CAL_DATASET = Path('artifacts/kws_corpus/calibration_dataset.txt')
HOST_LOGITS = Path('artifacts/kws_corpus/host_logits.npy')
HOST_PROBS = Path('artifacts/kws_corpus/host_probs.npy')
SIM_FP16 = Path('artifacts/kws_corpus/simulator_fp16_logits.npy')
SIM_I8 = Path('artifacts/kws_corpus/simulator_i8_logits.npy')
CONTRACT = Path('artifacts/kws_stage2_contract.json')
LOGITS_ONNX = Path('artifacts/kws_ref_model_logits.onnx')
SOFTMAX_ONNX = Path('artifacts/kws_ref_model.onnx')
I8_RKNN = Path('artifacts/kws_logits_i8_rk3576.rknn')
# measured fp16 artifacts carried over from Stages 1 and 0 (already on the board)
FP16_LOGITS_RKNN_SHA256 = 'd8f1bd2ea97822fd1d607ccbaef220150bc826a740fbc4ca3111189a2b3f2249'
SOFTMAX_RKNN_SHA256 = 'b6dd92fba7ee3d2158596708dafb5a085e831a1a2e2df31d80c9e259521a92c3'
ROWS, RUN = 'corpus_rows.jsonl', 'corpus_run.json'


# --- statistics (pure) -------------------------------------------------------

def wilson_interval(k, n, z=Z95):
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f'need 0 <= k <= n and n > 0, got k={k}, n={n}')
    p, z2 = k / n, z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    # the k = 0 / k = n endpoints are exactly 0 / 1; avoid round-off there
    return (0.0 if k == 0 else max(0.0, center - half)), (1.0 if k == n else min(1.0, center + half))


def proportion(k, n):
    lo, hi = wilson_interval(k, n)
    return {'k': k, 'n': n, 'rate': k / n, 'wilson95': [lo, hi]}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant pair counts b, c
    (binomial test of b against Binomial(b + c, 1/2))."""
    if b < 0 or c < 0:
        raise ValueError('discordant counts must be non-negative')
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n
    return min(1.0, 2 * tail)


def confusion_matrix(true, pred, n_classes=len(LABELS)):
    """Rows: true class; columns: predicted class."""
    if len(true) != len(pred):
        raise ValueError('true and predicted labels differ in length')
    m = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(true, pred):
        if not (0 <= t < n_classes and 0 <= p < n_classes):
            raise ValueError(f'label out of range: true={t}, predicted={p}')
        m[t][p] += 1
    return m


def per_class_recall(matrix):
    return [proportion(row[k], sum(row)) if sum(row) else None for k, row in enumerate(matrix)]


def accuracy(true, pred):
    return proportion(sum(int(t == p) for t, p in zip(true, pred)), len(true))


def paired(true, host, board):
    """Paired host/board top-1 comparison on the same clips: agreement rate and
    the discordant correct/incorrect pairs behind an exact McNemar test."""
    host_only = sum(1 for t, h, b in zip(true, host, board) if h == t and b != t)
    board_only = sum(1 for t, h, b in zip(true, host, board) if b == t and h != t)
    return {'top1_agreement': proportion(sum(int(h == b) for h, b in zip(host, board)), len(true)),
            'host_correct_board_wrong': host_only, 'board_correct_host_wrong': board_only,
            'mcnemar_exact_p': mcnemar_exact(host_only, board_only)}


# --- per-clip contracts (pure) ----------------------------------------------

def top1_margin(z):
    s = np.sort(np.asarray(z, np.float64).reshape(-1))
    return float(s[-1] - s[-2])


def clip_tolerance(sim, ref):
    """Stage 1's contract L derivation for one clip: scale = max(simulator
    deviation, fp16 output rounding floor), atol = choose_atol(scale), rtol 0.
    Unlike justify(), never raises: the 25%-of-peak and simulator top-1 checks
    are recorded per clip instead."""
    sim = np.asarray(sim, np.float64).reshape(-1)
    ref = np.asarray(ref, np.float64).reshape(-1)
    deviation = float(np.max(np.abs(sim - ref)))
    floor = fp16_rounding_floor(ref)
    atol = choose_atol(max(deviation, floor))
    peak = float(np.max(np.abs(ref)))
    return {'atol': atol, 'simulator_max_abs_deviation': deviation, 'analytic_floor': floor,
            'tolerance_scale_source': 'simulator' if deviation >= floor else 'analytic_floor',
            'atol_fraction_of_peak': atol / peak,
            'atol_within_max_fraction_of_peak': atol <= MAX_FRACTION_OF_PEAK * peak,
            'simulator_top1_match': int(np.argmax(sim)) == int(np.argmax(ref)),
            'reference_top1_margin': top1_margin(ref),
            'reference_elements_above_atol': int((np.abs(ref) > atol).sum())}


def contract_l(out, ref, atol):
    """Contract L on one call: finite, element count, every logit within
    atol (rtol 0) of the fp32 reference, and top-1 match."""
    out = np.asarray(out, np.float32).reshape(-1)
    ref = np.asarray(ref, np.float32).reshape(-1)
    e = evaluate(out, ref, atol, 0.0)
    top1 = bool(e['shape_ok'] and int(np.argmax(out)) == int(np.argmax(ref)))
    err = e['max_abs_error']
    return {'pass': bool(e['correct'] and top1), 'numeric_ok': e['correct'], 'top1_match': top1,
            'max_abs_error': err, 'error_over_atol': None if err is None else err / atol}


def contract_p(out, p):
    """Contract P (Stage 1, unchanged) on one call, plus whether the element
    bound alone holds (the top-1 requirement separated out)."""
    r = check_fp16_softmax(out, p)
    return {**r, 'pass': r['correct'],
            'elements_within_bound': bool(r['finite'] and r['shape_ok'] and r['max_error_over_bound'] <= 1)}


def softmax_output_post_hoc(out, p, atol, board_logits=None):
    """POST HOC, written after the Stage 2 board data had been seen: where
    contract P's element bound fails and how the fp16 softmax represents
    probabilities below the minimum normal. Describes only; no verdict changes.
    out, p: [clips, k] board fp16 softmax outputs and fp32 probabilities;
    atol: per-clip contract L tolerances; board_logits: the fp16 logits
    model's board outputs on the same clips (a different RKNN build)."""
    out, p = np.asarray(out, np.float64), np.asarray(p, np.float64)
    bound = fp16_softmax_bound(p)
    err = np.abs(out - p)
    viol = err > bound
    bands = (('below_min_normal', p < FP16_MIN_NORMAL),
             ('min_normal_to_0.01', (p >= FP16_MIN_NORMAL) & (p < 0.01)),
             ('0.01_to_0.5', (p >= 0.01) & (p < 0.5)), ('at_least_0.5', p >= 0.5))
    below = p < FP16_MIN_NORMAL
    floored = below & (out == FP16_MIN_NORMAL)
    subnormal = below & (out > 0) & (out < FP16_MIN_NORMAL)
    rows = np.arange(len(p))
    peak = p.argmax(1)
    peak_p, peak_out = p[rows, peak], out[rows, peak]
    steps = (peak_out - peak_p) / fp16_ulp(peak_p)
    clip_floor, clip_sub = floored.any(1), subnormal.any(1)
    envelope = p * np.expm1(2 * np.asarray(atol, np.float64))[:, None] + bound
    result = {
        'elements': int(p.size), 'violating_elements': int(viol.sum()),
        'violations_by_reference_probability': {n: {'elements': int(m.sum()), 'violations': int((viol & m).sum())}
                                                for n, m in bands},
        'violating_relative_error': None if not viol.any() else {
            'median': float(np.median((err / p)[viol])), 'max': float((err / p)[viol].max())},
        'clips_within_contract_L_envelope': int((err <= envelope).all(1).sum()),
        'below_min_normal': {'elements': int(below.sum()), 'output_min_normal': int(floored.sum()),
                             'output_subnormal': int(subnormal.sum()), 'output_zero': int((below & (out == 0)).sum()),
                             'output_above_min_normal': int((below & (out > FP16_MIN_NORMAL)).sum()),
                             'clips_floored': int(clip_floor.sum()), 'clips_subnormal': int(clip_sub.sum()),
                             'clips_both': int((clip_floor & clip_sub).sum()),
                             'floored_clips_min_peak': float(peak_p[clip_floor].min()) if clip_floor.any() else None,
                             'subnormal_clips_max_peak': float(peak_p[clip_sub].max()) if clip_sub.any() else None,
                             'clips_peak_above_0.999': int((peak_p > 0.999).sum()),
                             'clips_peak_above_0.999_floored': int((clip_floor & (peak_p > 0.999)).sum())},
        'peak': {'clips_output_below_reference': int((peak_out < peak_p).sum()),
                 'violations': int(viol[rows, peak].sum()),
                 'error_in_fp16_ulps': {'median': float(np.median(steps)),
                                        'p5': float(np.percentile(steps, 5)), 'p95': float(np.percentile(steps, 95))}},
        'output_sum': {'min': float(out.sum(1).min()), 'max': float(out.sum(1).max())}}
    if board_logits is not None:
        q = np.stack([softmax(z) for z in board_logits])
        ratio = np.abs(out - q) / fp16_softmax_bound(q)
        result['vs_softmax_of_board_fp16_logits'] = {
            'clips_within_bound': int((ratio <= 1).all(1).sum()), 'max_error_over_bound': float(ratio.max())}
    return result


def per_clip(calls, evaluate_call):
    """A clip passes only if every call of it passes. calls: [n_calls][n_clips] outputs."""
    results = [[evaluate_call(i, out) for i, out in enumerate(call)] for call in calls]
    return [{'pass': all(r[i]['pass'] for r in results), 'calls': [r[i] for r in results]}
            for i in range(len(results[0]))]


# --- I/O ---------------------------------------------------------------------

def read_clips(path=CLIPS):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_features(path=FEATURES):
    x = np.load(path, allow_pickle=False).astype(np.float32)
    if x.ndim != 4 or x.shape[1:] != (1, 49, 10):
        raise SystemExit(f'FAIL: {path} has shape {x.shape}, expected (n, 1, 49, 10)')
    return x


def run_corpus(backend, x, passes, warmup):
    """Each pass: `warmup` discarded calls on clip 0, then every clip once,
    timed by benchmark.timed_iteration (copy -> synchronous call -> argmax)."""
    rows = []
    for p in range(passes):
        for _ in range(warmup):
            backend.infer(x[0:1])
        for i in range(len(x)):
            durations, _, flat, top = timed_iteration(backend, x[i:i + 1])
            rows.append({'pass': p, 'index': i, 'top1': top, 'output': flat.tolist(), **durations})
    return rows


def run_to_dir(backend_name, model, features, out, passes, warmup, core_mask='0'):
    x = load_features(features)
    backend = OrtBackend(model) if backend_name == 'ort' else RknnBackend(model, core_mask)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    load_pre, start = loadavg(), datetime.now(timezone.utc).isoformat()
    try:
        rows = run_corpus(backend, x, passes, warmup)
    finally:
        backend.close()
    meta = {'utc_start': start, 'utc_end': datetime.now(timezone.utc).isoformat(),
            'backend': backend_name, 'runtime': backend.runtime, 'runtime_version': backend.runtime_version,
            'runtime_library': getattr(backend, 'runtime_library', None),
            'npu_core_mask_requested': getattr(backend, 'core_mask_requested', None),
            'npu_core_mask_accepted': None,  # not exposed by RKNNLite
            'model_file': model, 'model_sha256': sha(model),
            'features_file': features, 'features_sha256': sha(features), 'clips': len(x),
            'passes': passes, 'warmup_per_pass': warmup, 'rows': len(rows),
            'clock': 'time.perf_counter_ns', 'timing': 'benchmark.timed_iteration; inference_us is '
                                                      'synchronous call wall time, not accelerator time',
            'script_sha256': sha(__file__), 'numpy_version': np.__version__, **git_provenance(),
            'container_image': os.environ.get('CONTAINER_IMAGE'),
            'container_image_id': os.environ.get('CONTAINER_IMAGE_ID') or None,
            'resolved_packages': resolved_packages(), 'host': host_provenance(),
            'loadavg_pre': load_pre, 'loadavg_post': loadavg()}
    (out / ROWS).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / RUN).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({k: meta[k] for k in ('model_sha256', 'features_sha256', 'rows', 'runtime_library')}, indent=2))


def run(a):
    run_to_dir(a.backend, a.model, a.features, a.out, a.passes, a.warmup, a.core_mask)


def load_run(d):
    d = Path(d)
    meta = json.loads((d / RUN).read_text())
    rows = [json.loads(line) for line in (d / ROWS).read_text().splitlines() if line.strip()]
    if len(rows) != meta['passes'] * meta['clips']:
        raise SystemExit(f'FAIL: {d}: {len(rows)} rows, expected {meta["passes"]} x {meta["clips"]}')
    calls = np.zeros((meta['passes'], meta['clips'], len(rows[0]['output'])), np.float32)
    for r in rows:
        calls[r['pass'], r['index']] = r['output']
    return meta, rows, calls


def host(a):
    refs = {}
    for name, model, ref in (('logits', a.logits_model, HOST_LOGITS), ('softmax', a.softmax_model, HOST_PROBS)):
        out = f'{a.out_prefix}_{name}'
        run_to_dir('ort', model, a.features, out, passes=1, warmup=a.warmup)
        _, _, calls = load_run(out)
        np.save(ref, calls[0])
        refs[name] = calls[0].astype(np.float64)
    # the strip removed exactly the softmax, on every clip (Stage 1 checked one input)
    dev = max(float(np.max(np.abs(softmax(z) - p))) for z, p in zip(refs['logits'], refs['softmax']))
    same_top1 = bool((refs['logits'].argmax(1) == refs['softmax'].argmax(1)).all())
    if dev > 1e-5 or not same_top1:
        raise SystemExit(f'FAIL: host softmax of the logits model deviates {dev} from the softmax model')
    labels = [int(c['label']) for c in read_clips(a.clips)]
    print(json.dumps({'host_fp32_accuracy': accuracy(labels, refs['logits'].argmax(1).tolist()),
                      'host_softmax_vs_softmax_model_max_abs_deviation': dev,
                      'host_logits_sha256': sha(HOST_LOGITS), 'host_probs_sha256': sha(HOST_PROBS)}, indent=2))


def contract(a):
    from simulator_tolerance import rk3576_simulator
    x = load_features(a.features)
    ref = np.load(HOST_LOGITS, allow_pickle=False).astype(np.float64)
    labels = [int(c['label']) for c in read_clips(a.clips)]
    sims = {}
    for name, dataset, path in (('fp16', None, SIM_FP16), ('i8', str(CAL_DATASET), SIM_I8)):
        with rk3576_simulator(str(LOGITS_ONNX), dataset=dataset) as infer:
            sims[name] = np.stack([np.asarray(infer(x[i:i + 1]), np.float32).reshape(-1) for i in range(len(x))])
        np.save(path, sims[name])
    clips = [{'index': i, **clip_tolerance(s, r)} for i, (s, r) in enumerate(zip(sims['fp16'], ref))]
    atols = [c['atol'] for c in clips]
    host_top1 = ref.argmax(1).tolist()
    from importlib.metadata import version
    basis = {
        'contract': 'Stage 2 contract L per clip: Stage 1 derivation (scale = max(rk3576 simulator '
                    'deviation, fp16 output rounding floor); atol = 4x scale rounded up to one '
                    'significant figure; rtol 0) applied to each clip against its ORT fp32 reference '
                    'logits; a clip passes only if every board call is finite, element-count-correct, '
                    'within atol_i, and top-1 = reference top-1. Contract P unchanged from Stage 1, '
                    'against the ORT fp32 softmax-model probabilities.',
        'measured_artifacts': {'fp16_logits_rknn_sha256': FP16_LOGITS_RKNN_SHA256,
                               'softmax_rknn_sha256': SOFTMAX_RKNN_SHA256, 'i8_logits_rknn_sha256': sha(I8_RKNN)},
        'features_sha256': sha(a.features), 'clips_sha256': sha(a.clips),
        'corpus_manifest_sha256': sha(CORPUS_MANIFEST), 'calibration_dataset_sha256': sha(CAL_DATASET),
        'logits_onnx_sha256': sha(LOGITS_ONNX), 'softmax_onnx_sha256': sha(SOFTMAX_ONNX),
        'host_logits_sha256': sha(HOST_LOGITS), 'host_probs_sha256': sha(HOST_PROBS),
        'simulator_fp16_logits_sha256': sha(SIM_FP16), 'simulator_i8_logits_sha256': sha(SIM_I8),
        'rknn_toolkit2_version': version('rknn-toolkit2'),
        'atol_summary': {'min': min(atols), 'max': max(atols), 'median': float(np.median(atols)),
                         'distinct': {str(v): atols.count(v) for v in sorted(set(atols))}},
        'clips_scale_from_simulator': sum(c['tolerance_scale_source'] == 'simulator' for c in clips),
        'clips_atol_above_max_fraction_of_peak': sum(not c['atol_within_max_fraction_of_peak'] for c in clips),
        'clips_simulator_top1_mismatch': [c['index'] for c in clips if not c['simulator_top1_match']],
        'clips_reference_margin_within_2_atol': [c['index'] for c in clips
                                                 if c['reference_top1_margin'] <= 2 * c['atol']],
        'predicted': {'host_fp32_accuracy': accuracy(labels, host_top1),
                      'simulator_fp16_accuracy': accuracy(labels, sims['fp16'].argmax(1).tolist()),
                      'simulator_i8_accuracy': accuracy(labels, sims['i8'].argmax(1).tolist()),
                      'simulator_fp16_vs_host': paired(labels, host_top1, sims['fp16'].argmax(1).tolist()),
                      'simulator_i8_vs_host': paired(labels, host_top1, sims['i8'].argmax(1).tolist())},
        'clips': clips}
    CONTRACT.write_text(json.dumps(basis, indent=2) + '\n')
    print(json.dumps({k: v for k, v in basis.items() if k != 'clips'}, indent=2))


def variant(dirs, expected_sha, features_sha):
    """Loads every invocation of one measured artifact; refuses a run of any
    other model or corpus. Returns metas, all calls stacked [calls, clips, k],
    and per-pass wall-time percentiles."""
    metas, calls, latency = [], [], []
    for d in dirs:
        meta, rows, c = load_run(d)
        if meta['model_sha256'] != expected_sha or meta['features_sha256'] != features_sha:
            raise SystemExit(f'FAIL: {d} is not the pre-registered model/corpus')
        metas.append({'dir': str(d), **meta})
        calls.append(c)
        for p in range(meta['passes']):
            batch = [r for r in rows if r['pass'] == p]
            latency.append({'dir': str(d), 'pass': p,
                            'inference_us': percentiles([r['inference_us'] for r in batch]),
                            'total_us': percentiles([r['total_us'] for r in batch])})
    return metas, np.concatenate(calls), latency


def disagreements(clips, labels, host_top1, board_top1, ref):
    return [{'index': i, 'clip_id': clips[i]['clip_id'], 'label': LABELS[labels[i]],
             'host': LABELS[host_top1[i]], 'board': LABELS[board_top1[i]],
             'host_top1_margin': top1_margin(ref[i])}
            for i in range(len(labels)) if host_top1[i] != board_top1[i]]


def analyze(a):
    basis = json.loads(Path(a.contract).read_text())
    for path, key in ((a.features, 'features_sha256'), (a.clips, 'clips_sha256'),
                      (HOST_LOGITS, 'host_logits_sha256'), (HOST_PROBS, 'host_probs_sha256')):
        if sha(path) != basis[key]:
            raise SystemExit(f'FAIL: {path} does not match the pre-registered {key}')
    clips = read_clips(a.clips)
    labels = [int(c['label']) for c in clips]
    ref = np.load(HOST_LOGITS, allow_pickle=False).astype(np.float64)
    probs = np.load(HOST_PROBS, allow_pickle=False).astype(np.float64)
    sim_i8 = np.load(SIM_I8, allow_pickle=False)
    sim_fp16 = np.load(SIM_FP16, allow_pickle=False).astype(np.float64)
    host_top1 = ref.argmax(1).tolist()
    pinned = basis['measured_artifacts']
    atol = [c['atol'] for c in basis['clips']]
    board_logits = None
    result = {'host_fp32': {'accuracy': accuracy(labels, host_top1),
                            'confusion': confusion_matrix(labels, host_top1)}}
    result['host_fp32']['per_class_recall'] = per_class_recall(result['host_fp32']['confusion'])

    groups = (('board_fp16', a.fp16, pinned['fp16_logits_rknn_sha256']),
              ('board_i8', a.i8, pinned['i8_logits_rknn_sha256']),
              ('board_fp16_softmax', a.softmax, pinned['softmax_rknn_sha256']))
    for name, dirs, expected in groups:
        if not dirs:
            continue
        metas, calls, latency = variant(dirs, expected, basis['features_sha256'])
        top1 = calls[0].argmax(1).tolist()
        cm = confusion_matrix(labels, top1)
        r = {'invocations': [{k: m[k] for k in ('dir', 'utc_start', 'model_sha256', 'runtime_library',
                                               'passes', 'git_commit', 'git_dirty', 'loadavg_pre')}
                             for m in metas],
             'calls_per_clip': len(calls),
             'outputs_identical_across_calls': bool((calls == calls[0]).all()),
             'top1_identical_across_calls': bool((calls.argmax(2) == calls[0].argmax(1)).all()),
             'accuracy': accuracy(labels, top1), 'vs_host': paired(labels, host_top1, top1),
             'confusion': cm, 'per_class_recall': per_class_recall(cm),
             'disagreements_with_host': disagreements(clips, labels, host_top1, top1, ref),
             'latency': latency}
        if name == 'board_fp16':
            board_logits = calls[0]
            ev = per_clip(calls, lambda i, out: contract_l(out, ref[i], atol[i]))
            r['contract_L'] = summarize_contract(ev, basis, 'error_over_atol')
            b = calls[0].astype(np.float64)
            board_dev, sim_dev = np.abs(b - ref).max(1), np.abs(sim_fp16 - ref).max(1)
            r['vs_simulator_fp16'] = {  # descriptive: the simulator is a scale, not a bound
                'elements_identical': int((b == sim_fp16).sum()), 'elements': int(b.size),
                'clips_identical': int((b == sim_fp16).all(1).sum()),
                'max_abs_difference': float(np.abs(b - sim_fp16).max()),
                'clips_board_deviation_above_simulator': int((board_dev > sim_dev).sum()),
                'max_board_over_simulator_deviation': float((board_dev / sim_dev).max())}
        elif name == 'board_fp16_softmax':
            ev = per_clip(calls, lambda i, out: contract_p(out, probs[i]))
            r['contract_P'] = summarize_contract(ev, basis, 'max_error_over_bound')
            r['contract_P']['clips_elements_within_bound'] = proportion(
                sum(all(c['elements_within_bound'] for c in e['calls']) for e in ev), len(ev))
            r['contract_P_post_hoc'] = softmax_output_post_hoc(calls[0], probs, atol, board_logits)
        else:
            err = np.max(np.abs(calls[0].astype(np.float64) - ref), axis=1)
            r['logits_max_abs_error_vs_host'] = {'median': float(np.median(err)),
                                                'p95': float(np.percentile(err, 95)), 'max': float(err.max())}
            r['top1_vs_simulator_i8'] = proportion(int((calls[0].argmax(1) == sim_i8.argmax(1)).sum()),
                                                   len(labels))
        result[name] = r
    Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: {kk: v[kk] for kk in ('accuracy', 'vs_host', 'contract_L', 'contract_P')
                          if kk in v} for k, v in result.items()}, indent=2))


def summarize_contract(ev, basis, ratio_key):
    """Per-clip pass rate; failures split into numeric vs top-1-only, and the
    top-1-only ones on clips whose reference top-1 margin is within 2 atol_i."""
    near_tie = set(basis['clips_reference_margin_within_2_atol'])
    failed = [i for i, e in enumerate(ev) if not e['pass']]
    numeric_key = 'numeric_ok' if ratio_key == 'error_over_atol' else 'elements_within_bound'
    numeric = [i for i in failed if not all(c[numeric_key] for c in ev[i]['calls'])]
    top1_only = [i for i in failed if i not in numeric]
    ratios = [max(c[ratio_key] for c in e['calls'] if c.get(ratio_key) is not None)
              for e in ev if all(c.get(ratio_key) is not None for c in e['calls'])]
    return {'clips_pass': proportion(len(ev) - len(failed), len(ev)),
            'failed_numeric': numeric, 'failed_top1_only': top1_only,
            'failed_top1_only_near_tie': [i for i in top1_only if i in near_tie],
            'clips_with_non_finite_or_wrong_count': len(ev) - len(ratios),
            f'max_{ratio_key}': None if not ratios else {
                'median': float(np.median(ratios)), 'p95': float(np.percentile(ratios, 95)),
                'max': float(max(ratios))}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['run', 'host', 'contract', 'analyze'])
    p.add_argument('--features', default=str(FEATURES))
    p.add_argument('--clips', default=str(CLIPS))
    p.add_argument('--backend', choices=['ort', 'rknn'])
    p.add_argument('--model')
    p.add_argument('--core-mask', choices=list(RknnBackend.CORE_MASKS), default='0')
    p.add_argument('--passes', type=int, default=3)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--out', help='run: results dir; analyze: JSON report')
    p.add_argument('--out-prefix', default='results_kws_stage2_host', help='host: results dir prefix')
    p.add_argument('--logits-model', default=str(LOGITS_ONNX))
    p.add_argument('--softmax-model', default=str(SOFTMAX_ONNX))
    p.add_argument('--contract', default=str(CONTRACT))
    p.add_argument('--fp16', nargs='*', default=[], help='analyze: run dirs of the fp16 logits RKNN')
    p.add_argument('--i8', nargs='*', default=[], help='analyze: run dirs of the int8 logits RKNN')
    p.add_argument('--softmax', nargs='*', default=[], help='analyze: run dirs of the Stage 0 softmax RKNN')
    a = p.parse_args()
    if a.mode == 'run' and not (a.backend and a.model and a.out):
        p.error('--mode run needs --backend, --model, --out')
    if a.passes < 1 or a.warmup < 0:
        p.error('passes must be positive; warmup must not be negative')
    {'run': run, 'host': host, 'contract': contract, 'analyze': analyze}[a.mode](a)


if __name__ == '__main__':
    main()
