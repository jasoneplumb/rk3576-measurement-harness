#!/usr/bin/env python3
"""KWS Stage 3 (issue #3): MFCC feature extraction on the board as a timed
stage, from pinned WAV clips, with a feature-equivalence contract against the
TensorFlow pipeline (docs/results-kws-stage3.md).

  --mode tolerance  rkbase-kws (TensorFlow): draws the seeded clip subset and
                    writes the board bundle (subset.csv + its WAVs). Runs the
                    reference TF MFCC graph in float32 (must reproduce Stage
                    2's pinned features byte for byte) and in float64.
                    Contract F's tolerance scale is TF's own float32 error,
                    max |tf32 - tf64|, over the clips NOT in the subset.
  --mode contract   rkbase-convert: Stage 2's contract L per clip for the
                    subset (rk3576 simulator over the corpus, checked against
                    Stage 2's recorded hashes), plus contract F and every pin,
                    in one file written before any board call.
  --mode run        board (RKNNLite) or rkbase (ORT): every subset clip
                    through WAV decode -> waveform -> MFCC (mfcc.py, NumPy
                    only) -> inference call -> argmax, each boundary timed with
                    perf_counter_ns. Raw rows and the extracted features only.
  --mode analyze    rkbase: contracts F and L per clip, determinism, and the
                    per-stage latency split, all from the raw rows.

Board copies of mfcc.py, prepare_kws.py, and this file are needed next to
benchmark.py and probe_output.py.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import (OrtBackend, RknnBackend, evaluate, git_provenance, host_provenance, loadavg,
                       percentiles, resolved_packages, sha)
from mfcc import WINDOW_SAMPLES, MfccFrontEnd, decode_wav, mel_weight_matrix, waveform

KWS_CORPUS = Path('artifacts/kws_corpus')
FEATURES = KWS_CORPUS / 'test_features.npy'     # Stage 2: reference TF float32 MFCCs, all 1000 clips
CLIPS = KWS_CORPUS / 'test_clips.csv'
CORPUS_WAV_DIR = KWS_CORPUS / 'wav'
HOST_LOGITS = KWS_CORPUS / 'host_logits.npy'
STAGE3 = Path('artifacts/kws_stage3')
SUBSET = STAGE3 / 'subset.csv'
WAV_DIR = STAGE3 / 'wav'
TF64_FEATURES = STAGE3 / 'tf64_features.npy'
SIM_FP16 = STAGE3 / 'simulator_fp16_logits.npy'
FEATURE_TOLERANCE = STAGE3 / 'feature_tolerance.json'
CONTRACT = Path('artifacts/kws_stage3_contract.json')
LOGITS_ONNX = Path('artifacts/kws_ref_model_logits.onnx')
EXPORT_MANIFEST = Path('artifacts/kws_export.json')
MFCC_SOURCE = Path(__file__).resolve().parent / 'mfcc.py'
ROWS, RUN, RUN_FEATURES = 'pipeline_rows.jsonl', 'pipeline_run.json', 'features.npy'

SUBSET_SIZE, SUBSET_SEED = 100, 3
FEATURE_MARGIN = 4.0                 # as every tolerance in this repository (simulator_tolerance.MARGIN)
MAX_FRACTION_OF_INT8_LSB = 0.1       # contract F must stay 10x finer than upstream's int8 feature step
STAGES = ('decode_us', 'preprocess_us', 'mfcc_us', 'inference_us', 'postprocess_us', 'total_us')
# Stage 2 records (docs/results-kws-stage2.md)
STAGE2 = {'features_sha256': 'b64e5a59dc97d5b8ca56b8478c2e96f73ae2bff0e0e63e93e781d1b3742f204b',
          'clips_sha256': '59f99a0330ec5b6dacd3a47a3959c267697b71dbc02ef0860a91cdb2629dd889',
          'host_logits_sha256': '785da7a660e96e2b9936993c2988f8fb3e2c2dddcce527811aecfc4410d92b8d',
          'logits_onnx_sha256': 'f54e2f32e6bf603857cd38f8547d3a4a7aeb84132b91cf4267762d22780be1de',
          'fp16_logits_rknn_sha256': 'd8f1bd2ea97822fd1d607ccbaef220150bc826a740fbc4ca3111189a2b3f2249',
          # only the abbreviation 16b42224…9f80 was committed; the full value was in the contract file
          'simulator_fp16_logits_sha256_abbrev': ('16b42224', '9f80')}


# --- pure helpers ------------------------------------------------------------

def select_subset(n, k=SUBSET_SIZE, seed=SUBSET_SEED):
    """k corpus indices drawn without replacement by RandomState(seed), sorted."""
    if not 0 < k <= n:
        raise ValueError(f'need 0 < k <= n, got k={k}, n={n}')
    return sorted(int(i) for i in np.random.RandomState(seed).choice(n, size=k, replace=False))


def parse_cpu_list(text):
    """Kernel cpu-list format ('0-3,6') -> sorted list of cpu ids."""
    cpus = set()
    for part in text.strip().split(','):
        if not part:
            continue
        lo, _, hi = part.partition('-')
        lo, hi = int(lo), int(hi or lo)
        if hi < lo:
            raise ValueError(f'bad cpu range {part!r}')
        cpus.update(range(lo, hi + 1))
    return sorted(cpus)


def derive_feature_tolerance(tf32, tf64, derivation, int8_scale):
    """Contract F's tolerance: scale = TF's own float32 error, max |tf32 -
    tf64| over the derivation clips; atol = FEATURE_MARGIN x scale rounded up
    to one significant figure; rtol 0. Refuses an atol that is not at least
    1/MAX_FRACTION_OF_INT8_LSB finer than upstream's int8 feature step."""
    from simulator_tolerance import choose_atol
    dev = np.abs(np.asarray(tf32, np.float64) - np.asarray(tf64, np.float64))
    dev = dev.reshape(len(dev), -1)
    d = dev[derivation]
    scale = float(d.max())
    atol = choose_atol(scale, FEATURE_MARGIN)
    if atol > MAX_FRACTION_OF_INT8_LSB * int8_scale:
        raise SystemExit(f'FAIL: feature atol {atol} is not {1 / MAX_FRACTION_OF_INT8_LSB:.0f}x finer than '
                         f'the int8 feature step {int8_scale}')
    clip, element = np.unravel_index(int(d.argmax()), d.shape)
    clip_max = d.max(1)
    return {'scale': scale, 'margin': FEATURE_MARGIN, 'atol': atol, 'rtol': 0.0,
            'derivation_clips': len(derivation),
            'scale_at': {'corpus_index': int(derivation[clip]), 'element': int(element),
                         'tf32_value': float(np.asarray(tf32).reshape(len(dev), -1)[derivation[clip], element])},
            'derivation_per_clip_max_deviation': {'median': float(np.median(clip_max)),
                                                  'p95': float(np.percentile(clip_max, 95)),
                                                  'max': scale},
            'int8_feature_step': int8_scale, 'atol_fraction_of_int8_step': atol / int8_scale,
            'max_fraction_of_int8_step': MAX_FRACTION_OF_INT8_LSB}


def wrong_front_ends():
    """Plausible implementation errors that contract F must be able to reject:
    {name: samples -> features}. Used only on the derivation clips."""
    symmetric = MfccFrontEnd()
    symmetric.window = np.hanning(WINDOW_SAMPLES)          # symmetric, not tf's periodic Hann
    unpadded = MfccFrontEnd()
    unpadded.fft_length = WINDOW_SAMPLES                   # no zero-padding to the 512-point FFT
    unpadded.mel = mel_weight_matrix(spectrogram_bins=WINDOW_SAMPLES // 2 + 1)
    exact = MfccFrontEnd()

    def max_abs(s):                                        # normalized by max |x| instead of upstream's max x
        return exact.features(waveform(s) * (float(s.max()) / float(np.abs(s.astype(np.int32)).max())))
    return {'symmetric_hann_window': symmetric, 'fft_without_zero_padding': unpadded,
            'max_abs_normalization': max_abs}


def discrimination(samples, tf32, clips, atol):
    """Per wrong front end: on how many of `clips` it changes the features at
    all, how many of those contract F rejects, and the median per-clip worst
    error in units of atol over the changed clips."""
    exact, out = MfccFrontEnd(), {}
    for name, front in wrong_front_ends().items():
        wrong = {i: front(samples[i]) for i in clips}
        changed = [i for i in clips if not np.array_equal(wrong[i], exact(samples[i]))]
        r = [contract_f(wrong[i], tf32[i], atol) for i in changed]
        out[name] = {'clips': len(clips), 'clips_changed': len(changed),
                     'clips_changed_rejected': sum(not c['pass'] for c in r),
                     'median_error_over_atol': float(np.median([c['error_over_atol'] for c in r])) if r else None}
    return out


def contract_f(x, ref, atol):
    """Contract F on one extraction: finite, element count, every feature
    within atol (rtol 0) of the TF float32 reference."""
    e = evaluate(np.asarray(x, np.float64).reshape(-1), np.asarray(ref, np.float64).reshape(-1), atol, 0.0)
    err = e['max_abs_error']
    return {'pass': e['correct'], 'finite': e['finite'], 'shape_ok': e['shape_ok'],
            'max_abs_error': err, 'error_over_atol': None if err is None else err / atol}


def timed_pipeline(front, backend, raw):
    """The measured region, one clip: WAV bytes (already in memory) -> int16
    -> normalized one-second waveform -> MFCC features -> synchronous infer ->
    flatten + argmax. No reference data enters it."""
    t0 = time.perf_counter_ns()
    samples = decode_wav(raw)
    t1 = time.perf_counter_ns()
    wav = waveform(samples)
    t2 = time.perf_counter_ns()
    x = front.features(wav)
    t3 = time.perf_counter_ns()
    out = backend.infer(x)
    t4 = time.perf_counter_ns()
    flat = np.asarray(out, np.float32).reshape(-1)
    top = int(np.argmax(flat))
    t5 = time.perf_counter_ns()
    return ({'decode_us': (t1 - t0) / 1000, 'preprocess_us': (t2 - t1) / 1000, 'mfcc_us': (t3 - t2) / 1000,
             'inference_us': (t4 - t3) / 1000, 'postprocess_us': (t5 - t4) / 1000,
             'total_us': (t5 - t0) / 1000}, x, flat, top)


def stage_split(rows):
    """Per-stage percentiles of one batch of rows, plus the per-clip share of
    total time spent in MFCC extraction and in the inference call."""
    out = {k: percentiles([r[k] for r in rows]) for k in STAGES}
    for k in ('mfcc_us', 'inference_us'):
        share = [r[k] / r['total_us'] for r in rows]
        out[f'{k[:-3]}_share_of_total_median'] = float(np.median(share))
    return out


def ranges_disjoint(a, b):
    """True if every value of a lies strictly below or strictly above every value of b."""
    return max(a) < min(b) or max(b) < min(a)


# --- I/O ---------------------------------------------------------------------

def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def wav_list_sha256(rows):
    return hashlib.sha256(''.join(r['wav_sha256'] + '\n' for r in rows).encode()).hexdigest()


def load_wavs(rows, wav_dir):
    """WAV bytes for every row, each SHA256-checked against the subset list."""
    data = []
    for r in rows:
        raw = (Path(wav_dir) / r['clip_id']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != r['wav_sha256']:
            raise SystemExit(f'FAIL: {r["clip_id"]} does not match its pinned SHA256')
        data.append(raw)
    return data


def check(path, want, what):
    if sha(path) != want:
        raise SystemExit(f'FAIL: {path} does not match the {what} SHA256 {want}')


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cpufreq_snapshot():
    """Governor and current frequency of every cpufreq policy (Linux sysfs,
    readable without root); empty where absent (macOS, most containers)."""
    base = Path('/sys/devices/system/cpu/cpufreq')
    return {p.name: {'cpus': read_text(p / 'related_cpus'), 'governor': read_text(p / 'scaling_governor'),
                     'cur_khz': read_text(p / 'scaling_cur_freq')}
            for p in sorted(base.glob('policy*'))} if base.exists() else {}


def cpus_allowed():
    for line in (read_text('/proc/self/status') or '').splitlines():
        if line.startswith('Cpus_allowed_list:'):
            return parse_cpu_list(line.split(':', 1)[1])
    return None


# --- modes -------------------------------------------------------------------

def tolerance(a):
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')  # as Stage 2's features run
    from kws_corpus import mfcc_fn
    check(FEATURES, STAGE2['features_sha256'], 'Stage 2 features')
    check(CLIPS, STAGE2['clips_sha256'], 'Stage 2 clip list')
    clips = read_csv(CLIPS)
    samples = [decode_wav(raw) for raw in load_wavs(clips, CORPUS_WAV_DIR)]
    subset = select_subset(len(clips))
    derivation = [i for i in range(len(clips)) if i not in set(subset)]

    mfcc32, mfcc64 = mfcc_fn('float32'), mfcc_fn('float64')
    tf32 = np.concatenate([mfcc32(s) for s in samples]).astype(np.float32)
    pinned = np.load(FEATURES, allow_pickle=False)
    if tf32.shape != pinned.shape or not np.array_equal(tf32, pinned):
        raise SystemExit('FAIL: the float32 TF graph does not reproduce Stage 2 features')
    tf64 = np.concatenate([mfcc64(s) for s in samples])
    STAGE3.mkdir(parents=True, exist_ok=True)
    np.save(TF64_FEATURES, tf64)

    WAV_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in subset:
        c = clips[i]
        (WAV_DIR / c['clip_id']).write_bytes((CORPUS_WAV_DIR / c['clip_id']).read_bytes())
        rows.append({'subset_index': len(rows), 'corpus_index': i, 'clip_id': c['clip_id'],
                     'label': c['label'], 'label_name': c['label_name'], 'samples': c['samples'],
                     'wav_sha256': c['wav_sha256']})
    with open(SUBSET, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    export = json.loads(EXPORT_MANIFEST.read_text())
    import tensorflow as tf
    held_out = np.abs(tf32[subset].astype(np.float64) - tf64[subset]).max()
    derived = derive_feature_tolerance(tf32, tf64, derivation, export['input']['int8_scale'])
    basis = {'contract': 'F: every extracted feature within atol (rtol 0) of the Stage 2 TF float32 feature',
             'scale_source': 'max |TF float32 - TF float64| of the reference MFCC graph over the corpus '
                             'clips not in the subset (TF\'s own float32 arithmetic error)',
             **derived,
             'discrimination_on_derivation_clips': discrimination(samples, tf32, derivation, derived['atol']),
             'subset': {'size': SUBSET_SIZE, 'seed': SUBSET_SEED,
                        'selection': 'numpy RandomState(seed).choice(1000, size, replace=False), sorted',
                        'indices': subset, 'csv_sha256': sha(SUBSET), 'wav_list_sha256': wav_list_sha256(rows),
                        'tf32_vs_tf64_max_abs_deviation': float(held_out)},
             'tf32_reproduces_stage2_features': True, 'features_sha256': sha(FEATURES),
             'tf64_features_sha256': sha(TF64_FEATURES), 'tensorflow_version': tf.__version__,
             'tf_enable_onednn_opts': os.environ['TF_ENABLE_ONEDNN_OPTS'], 'numpy_version': np.__version__}
    FEATURE_TOLERANCE.write_text(json.dumps(basis, indent=2) + '\n')
    print(json.dumps({k: v for k, v in basis.items() if k != 'subset'}, indent=2))


def contract(a):
    from corpus_eval import clip_tolerance
    from simulator_tolerance import rk3576_simulator
    for path, key in ((FEATURES, 'features_sha256'), (CLIPS, 'clips_sha256'),
                      (HOST_LOGITS, 'host_logits_sha256'), (LOGITS_ONNX, 'logits_onnx_sha256')):
        check(path, STAGE2[key], f'Stage 2 {key}')
    feature_basis = json.loads(FEATURE_TOLERANCE.read_text())
    check(SUBSET, feature_basis['subset']['csv_sha256'], 'subset list')
    subset = read_csv(SUBSET)
    x = np.load(FEATURES, allow_pickle=False)
    ref = np.load(HOST_LOGITS, allow_pickle=False).astype(np.float64)
    with rk3576_simulator(str(LOGITS_ONNX)) as infer:   # as corpus_eval --mode contract
        sim = np.stack([np.asarray(infer(x[i:i + 1]), np.float32).reshape(-1) for i in range(len(x))])
    np.save(SIM_FP16, sim)
    head, tail = STAGE2['simulator_fp16_logits_sha256_abbrev']
    sim_sha = sha(SIM_FP16)
    if not (sim_sha.startswith(head) and sim_sha.endswith(tail)):
        raise SystemExit(f'FAIL: simulator fp16 logits {sim_sha} do not reproduce Stage 2 ({head}…{tail})')
    clips = []
    for r in subset:
        i = int(r['corpus_index'])
        t = clip_tolerance(sim[i], ref[i])
        clips.append({'subset_index': int(r['subset_index']), 'corpus_index': i, 'clip_id': r['clip_id'],
                      'label': int(r['label']), 'atol': t['atol'], 'reference_logits': ref[i].tolist(),
                      'reference_top1': int(ref[i].argmax()), 'reference_top1_margin': t['reference_top1_margin'],
                      'tolerance_scale_source': t['tolerance_scale_source']})
    atols = [c['atol'] for c in clips]
    from importlib.metadata import version
    basis = {
        'contract_F': {**{k: feature_basis[k] for k in ('contract', 'scale_source', 'scale', 'margin', 'atol',
                                                        'rtol', 'derivation_clips', 'scale_at',
                                                        'atol_fraction_of_int8_step',
                                                        'discrimination_on_derivation_clips')},
                       'basis_file_sha256': sha(FEATURE_TOLERANCE),
                       'reference': 'Stage 2 TF float32 features (test_features.npy), sliced to the subset'},
        'contract_L': 'Stage 2 contract L per clip, unchanged (atol_i from the rk3576 simulator and the fp16 '
                      'output floor; rtol 0), against the Stage 2 ORT fp32 logits on the TF features; every '
                      'board call on board-extracted features must be finite, 12 elements, within atol_i, and '
                      'have the reference top-1',
        'measured_artifacts': {'fp16_logits_rknn_sha256': STAGE2['fp16_logits_rknn_sha256']},
        'mfcc_sha256': sha(MFCC_SOURCE),
        'subset': feature_basis['subset'], 'features_sha256': STAGE2['features_sha256'],
        'clips_sha256': STAGE2['clips_sha256'], 'host_logits_sha256': STAGE2['host_logits_sha256'],
        'logits_onnx_sha256': STAGE2['logits_onnx_sha256'], 'simulator_fp16_logits_sha256': sim_sha,
        'tf64_features_sha256': feature_basis['tf64_features_sha256'],
        'rknn_toolkit2_version': version('rknn-toolkit2'),
        'atol_L_summary': {'min': min(atols), 'max': max(atols), 'median': float(np.median(atols))},
        'clips_reference_margin_within_2_atol': [c['subset_index'] for c in clips
                                                 if c['reference_top1_margin'] <= 2 * c['atol']],
        'clips': clips}
    CONTRACT.write_text(json.dumps(basis, indent=2) + '\n')
    print(json.dumps({k: v for k, v in basis.items() if k not in ('clips', 'subset')}, indent=2))


def run_pipeline(front, backend, wavs, passes, warmup):
    """Each pass: `warmup` discarded full-pipeline calls on clip 0, then every
    clip once. Returns raw rows and the extracted features [passes, clips, ...]."""
    rows, feats = [], []
    for p in range(passes):
        for _ in range(warmup):
            timed_pipeline(front, backend, wavs[0])
        pass_feats = []
        for i, raw in enumerate(wavs):
            durations, x, flat, top = timed_pipeline(front, backend, raw)
            pass_feats.append(x)
            rows.append({'pass': p, 'subset_index': i, 'top1': top, 'output': flat.tolist(), **durations})
        feats.append(np.concatenate(pass_feats))
    return rows, np.stack(feats)


def run(a):
    allowed = cpus_allowed()
    if a.expect_cpus is not None and allowed != parse_cpu_list(a.expect_cpus):
        raise SystemExit(f'FAIL: process may run on cpus {allowed}, expected {a.expect_cpus}')
    subset = read_csv(a.subset)
    wavs = load_wavs(subset, a.wav_dir)       # SHA256-checked before any call
    front = MfccFrontEnd()                    # window, mel and DCT matrices: built once, untimed
    backend = OrtBackend(a.model) if a.backend == 'ort' else RknnBackend(a.model, a.core_mask)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    load_pre, freq_pre, start = loadavg(), cpufreq_snapshot(), datetime.now(timezone.utc).isoformat()
    try:
        rows, feats = run_pipeline(front, backend, wavs, a.passes, a.warmup)
    finally:
        backend.close()
    np.save(out / RUN_FEATURES, feats)
    meta = {'utc_start': start, 'utc_end': datetime.now(timezone.utc).isoformat(),
            'backend': a.backend, 'runtime': backend.runtime, 'runtime_version': backend.runtime_version,
            'runtime_library': getattr(backend, 'runtime_library', None),
            'npu_core_mask_requested': getattr(backend, 'core_mask_requested', None),
            'npu_core_mask_accepted': None,  # not exposed by RKNNLite
            'placement': a.placement, 'cpus_allowed': allowed, 'cpus_expected': a.expect_cpus,
            'thread_env': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
            'cpufreq_pre': freq_pre, 'cpufreq_post': cpufreq_snapshot(),
            'model_file': a.model, 'model_sha256': sha(a.model),
            'subset_file': a.subset, 'subset_sha256': sha(a.subset), 'wav_list_sha256': wav_list_sha256(subset),
            'clips': len(subset), 'passes': a.passes, 'warmup_per_pass': a.warmup, 'rows': len(rows),
            'features_file': RUN_FEATURES, 'features_sha256': sha(out / RUN_FEATURES),
            'feature_extractor': {'module': 'mfcc.py', 'sha256': sha(MFCC_SOURCE),
                                  'arithmetic': 'float64, cast to float32 features', 'dependencies': 'numpy'},
            'clock': 'time.perf_counter_ns',
            'timing': 'per clip: decode (WAV bytes in memory -> int16), preprocess (normalized one-second '
                      'waveform), mfcc (features, float32 NCHW), inference (synchronous call wall time, not '
                      'accelerator time), postprocess (flatten + argmax); WAV file reads happen before the '
                      'timed loop and are not measured',
            'script_sha256': sha(__file__), 'numpy_version': np.__version__, **git_provenance(),
            'container_image': os.environ.get('CONTAINER_IMAGE'),
            'container_image_id': os.environ.get('CONTAINER_IMAGE_ID') or None,
            'resolved_packages': resolved_packages(), 'host': host_provenance(),
            'loadavg_pre': load_pre, 'loadavg_post': loadavg()}
    (out / ROWS).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / RUN).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({k: meta[k] for k in ('placement', 'cpus_allowed', 'model_sha256', 'rows',
                                           'runtime_library')}, indent=2))


def load_run(d):
    d = Path(d)
    meta = json.loads((d / RUN).read_text())
    rows = [json.loads(line) for line in (d / ROWS).read_text().splitlines() if line.strip()]
    if len(rows) != meta['passes'] * meta['clips']:
        raise SystemExit(f'FAIL: {d}: {len(rows)} rows, expected {meta["passes"]} x {meta["clips"]}')
    if sha(d / RUN_FEATURES) != meta['features_sha256']:
        raise SystemExit(f'FAIL: {d / RUN_FEATURES} does not match its run record')
    feats = np.load(d / RUN_FEATURES, allow_pickle=False)
    calls = np.zeros((meta['passes'], meta['clips'], len(rows[0]['output'])), np.float32)
    for r in rows:
        calls[r['pass'], r['subset_index']] = r['output']
    return meta, rows, feats, calls


def summarize(ev, ratio_key, subset_rows):
    from corpus_eval import proportion
    failed = [i for i, e in enumerate(ev) if not e['pass']]
    ratios = [max(c[ratio_key] for c in e['calls']) for e in ev
              if all(c.get(ratio_key) is not None for c in e['calls'])]
    return {'clips_pass': proportion(len(ev) - len(failed), len(ev)),
            'failed': [{'subset_index': i, 'corpus_index': int(subset_rows[i]['corpus_index']),
                        'clip_id': subset_rows[i]['clip_id']} for i in failed],
            'clips_with_non_finite_or_wrong_count': len(ev) - len(ratios),
            f'max_{ratio_key}': None if not ratios else {
                'median': float(np.median(ratios)), 'p95': float(np.percentile(ratios, 95)),
                'max': float(max(ratios))}}


def feature_checks(feats, tf32, tf64, atol, subset_rows):
    """Contract F per clip over every extraction [calls, clips, ...], plus
    descriptive distance to TF's float64 run and determinism."""
    from corpus_eval import per_clip
    flat = feats.reshape(len(feats), len(tf32), -1)
    ev = per_clip(flat, lambda i, x: contract_f(x, tf32[i], atol))
    first = flat[0].astype(np.float64)
    ref32 = tf32.reshape(len(tf32), -1).astype(np.float64)
    ref64 = tf64.reshape(len(tf64), -1)
    return {'contract_F': summarize(ev, 'error_over_atol', subset_rows),
            'extractions_per_clip': len(flat),
            'identical_across_extractions': bool((flat == flat[0]).all()),
            'vs_tf32': {'elements_identical': int((first == ref32).sum()), 'elements': int(first.size),
                        'max_abs_difference': float(np.abs(first - ref32).max())},
            'vs_tf64': {'max_abs_difference': float(np.abs(first - ref64).max()),
                        'max_over_float32_half_ulp': float(
                            (np.abs(first - ref64) / (np.spacing(np.abs(ref64).astype(np.float32)) / 2)).max())},
            'tf32_vs_tf64_on_subset_max_abs': float(np.abs(ref32 - ref64).max())}


def analyze(a):
    from corpus_eval import accuracy, contract_l, per_clip
    basis = json.loads(Path(a.contract).read_text())
    for path, key in ((FEATURES, 'features_sha256'), (TF64_FEATURES, 'tf64_features_sha256')):
        check(path, basis[key], f'pre-registered {key}')
    check(a.subset, basis['subset']['csv_sha256'], 'pre-registered subset')
    subset_rows = read_csv(a.subset)
    idx = [int(r['corpus_index']) for r in subset_rows]
    tf32 = np.load(FEATURES, allow_pickle=False)[idx]
    tf64 = np.load(TF64_FEATURES, allow_pickle=False)[idx]
    clips = basis['clips']
    ref = np.array([c['reference_logits'] for c in clips], np.float64)
    labels = [c['label'] for c in clips]
    atol_f = basis['contract_F']['atol']
    result = {'contract_F_atol': atol_f, 'subset_size': len(clips),
              'host_fp32_accuracy_on_subset': accuracy(labels, ref.argmax(1).tolist())}

    def load(dirs, expected_model):
        runs = []
        for d in dirs:
            meta, rows, feats, calls = load_run(d)
            if meta['model_sha256'] != expected_model or meta['subset_sha256'] != basis['subset']['csv_sha256']:
                raise SystemExit(f'FAIL: {d} is not the pre-registered model/subset')
            if meta['feature_extractor']['sha256'] != basis['mfcc_sha256']:
                raise SystemExit(f'FAIL: {d} ran an MFCC extractor other than the pre-registered one')
            runs.append((d, meta, rows, feats, calls))
        return runs

    def latency(runs):
        out = []
        for d, meta, rows, _, _ in runs:
            for p in range(meta['passes']):
                out.append({'dir': str(d), 'placement': meta['placement'], 'pass': p,
                            **stage_split([r for r in rows if r['pass'] == p])})
        return out

    host_feats = None
    if a.host:
        runs = load(a.host, basis['logits_onnx_sha256'])
        feats = host_feats = np.concatenate([r[3] for r in runs])
        calls = np.concatenate([r[4] for r in runs]).astype(np.float64)
        result['host'] = {
            'invocations': [{'dir': str(d), 'utc_start': m['utc_start'], 'git_commit': m['git_commit'],
                             'git_dirty': m['git_dirty'], 'container_image_id': m['container_image_id']}
                            for d, m, *_ in runs],
            **feature_checks(feats, tf32, tf64, atol_f, subset_rows),
            'ort_logits_vs_reference_max_abs': float(np.abs(calls - ref).max()),
            'ort_top1_identical_to_reference': bool((calls.argmax(2) == ref.argmax(1)).all()),
            'latency_host_not_rk3576': latency(runs)}

    if a.board:
        runs = load(a.board, basis['measured_artifacts']['fp16_logits_rknn_sha256'])
        feats = np.concatenate([r[3] for r in runs])
        calls = np.concatenate([r[4] for r in runs])
        ev = per_clip(calls, lambda i, out: contract_l(out, ref[i], clips[i]['atol']))
        top1 = calls[0].argmax(1).tolist()
        board = {'invocations': [{'dir': str(d), **{k: m.get(k) for k in (
                     'utc_start', 'placement', 'cpus_allowed', 'model_sha256', 'runtime_library', 'git_commit',
                     'git_dirty', 'loadavg_pre', 'thread_env', 'cpufreq_pre', 'cpufreq_post', 'script_sha256')}}
                                 for d, m, *_ in runs],
                 **feature_checks(feats, tf32, tf64, atol_f, subset_rows),
                 'contract_L': summarize(ev, 'error_over_atol', subset_rows),
                 'calls_per_clip': len(calls),
                 'outputs_identical_across_calls': bool((calls == calls[0]).all()),
                 'accuracy': accuracy(labels, top1),
                 'top1_identical_to_host_fp32': int((np.array(top1) == ref.argmax(1)).sum()),
                 'near_tie_clips': basis['clips_reference_margin_within_2_atol'],
                 'latency': latency(runs)}
        if host_feats is not None:   # descriptive: same NumPy code, aarch64 board vs x86-64 container
            b, h = feats[0].reshape(len(clips), -1), host_feats[0].reshape(len(clips), -1)
            board['vs_host_extraction'] = {'elements_identical': int((b == h).sum()), 'elements': int(b.size),
                                           'max_abs_difference': float(np.abs(b.astype(np.float64) - h).max())}
        placements = {}
        for row in board['latency']:
            placements.setdefault(row['placement'], []).append(row)
        board['pass_medians_by_placement'] = {
            p: {k: [r[k]['median_us'] for r in v] for k in STAGES} for p, v in placements.items()}
        names = sorted(placements)
        board['placement_comparisons'] = [
            {'a': x, 'b': y, 'stage': k,
             'pass_median_ranges_disjoint': ranges_disjoint(board['pass_medians_by_placement'][x][k],
                                                            board['pass_medians_by_placement'][y][k])}
            for n, x in enumerate(names) for y in names[n + 1:] for k in ('mfcc_us', 'inference_us', 'total_us')]
        if a.stage2_board:
            meta2 = json.loads((Path(a.stage2_board) / 'corpus_run.json').read_text())
            if (meta2['model_sha256'], meta2['features_sha256']) != (
                    basis['measured_artifacts']['fp16_logits_rknn_sha256'], basis['features_sha256']):
                raise SystemExit(f'FAIL: {a.stage2_board} is not the Stage 2 fp16 run')
            s2 = {}
            for line in (Path(a.stage2_board) / 'corpus_rows.jsonl').read_text().splitlines():
                r = json.loads(line)
                if r['pass'] == 0:
                    s2[r['index']] = r['output']
            s2 = np.array([s2[i] for i in idx], np.float32)
            board['vs_stage2_board_logits_on_tf_features'] = {   # descriptive
                'elements_identical': int((calls[0] == s2).sum()), 'elements': int(s2.size),
                'clips_identical': int((calls[0] == s2).all(1).sum()),
                'max_abs_difference': float(np.abs(calls[0].astype(np.float64) - s2).max())}
        result['board'] = board
    Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
    summary = {k: {kk: v[kk] for kk in ('contract_F', 'contract_L', 'accuracy', 'identical_across_extractions',
                                        'pass_medians_by_placement') if kk in v}
               for k, v in result.items() if isinstance(v, dict) and k in ('host', 'board')}
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['tolerance', 'contract', 'run', 'analyze'])
    p.add_argument('--subset', default=str(SUBSET))
    p.add_argument('--wav-dir', default=str(WAV_DIR))
    p.add_argument('--backend', choices=['ort', 'rknn'])
    p.add_argument('--model')
    p.add_argument('--core-mask', choices=list(RknnBackend.CORE_MASKS), default='0')
    p.add_argument('--placement', default='unpinned', help='run: label recorded with the run')
    p.add_argument('--expect-cpus', help="run: refuse unless the process's allowed cpus are exactly these")
    p.add_argument('--passes', type=int, default=3)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--out', help='run: results dir; analyze: JSON report')
    p.add_argument('--contract', default=str(CONTRACT))
    p.add_argument('--host', nargs='*', default=[], help='analyze: host (ORT) run dirs')
    p.add_argument('--board', nargs='*', default=[], help='analyze: board (RKNN) run dirs')
    p.add_argument('--stage2-board', help='analyze: Stage 2 board fp16 run dir (descriptive comparison)')
    a = p.parse_args()
    if a.mode == 'run' and not (a.backend and a.model and a.out):
        p.error('--mode run needs --backend, --model, --out')
    if a.mode == 'analyze' and not a.out:
        p.error('--mode analyze needs --out')
    if a.passes < 1 or a.warmup < 0:
        p.error('passes must be positive; warmup must not be negative')
    {'tolerance': tolerance, 'contract': contract, 'run': run, 'analyze': analyze}[a.mode](a)


if __name__ == '__main__':
    main()
