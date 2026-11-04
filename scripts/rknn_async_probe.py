#!/usr/bin/env python3
"""Semantics probe for RKNNLite async_mode (issue #21, phase 1). Board-only.

This is a probe, not a measurement and not a registered experiment: it
establishes WHAT `init_runtime(async_mode=True)` does on this runtime, so a
later phase can decide how (or whether) it maps onto the frozen engine
boundaries (docs/design-engine-interface.md). Wall times are descriptive,
per-pass, with n; they are synchronous host call boundaries, never NPU
execution time, and no device event is implied by them.

Method:
- K+1 DISTINCT inputs: input 0 is the harness input (its sync output is also
  checked against the stored reference); 1..K-1 are seeded normal draws;
  input K is a FLUSH input used only after the K probe calls.
- A sync pass (async_mode=False) gives every input's expected output: the
  references. Attribution is by BIT-EXACT equality to a reference: the NPU
  path is deterministic per input, while the harness tolerance cannot
  separate this model's small outputs (first board run, 2026-11-04: 170 of
  528 reference pairs within 2e-3/0.05, 0 exact duplicates). Exact duplicates
  are reported as ambiguous, never assumed; the tolerance is used only to
  check input 0 against the stored reference.
- Async passes (fresh context each, async_mode=True): K calls on inputs
  0..K-1, then FLUSH calls on input K. Each returned output is attributed to
  the input whose reference it equals; lag = call index - matched index.
- get_frame_id=True makes inference() return [outputs..., id, id]: the frame
  id get_outputs() reports, then the one run() reports (the wrapper appends
  it). The output id is compared with the matched index and the run id with
  the call index.
- The vendor wrapper's inference() is set_inputs -> run -> get_outputs; when
  the runtime object allows it, run() and get_outputs() are timed separately
  to see which one blocks.

Passes: sync; sync with frame ids (are ids async-specific?); async
back-to-back; async with a gap between calls (does the lag depend on
timing?); async without frame ids; async + core mask; sync + the same core
mask (timing comparison at that mask).
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import (RKNN_DEFAULT_ATOL, RKNN_DEFAULT_RTOL, git_provenance, mapped_runtime_library,
                       percentiles, sha)

SCHEMA = 'rknn-async-probe-0.2'


def make_inputs(base, k, seed):
    """k probe inputs (base first) plus one flush input, all distinct, float32 C-contiguous."""
    rng = np.random.default_rng(seed)
    base = np.ascontiguousarray(base, dtype=np.float32)
    draws = [rng.standard_normal(base.shape).astype(np.float32) for _ in range(k)]
    return [base] + draws


def match(out, refs):
    """Indices of every reference this output equals bit-exactly (as float32)."""
    a = np.asarray(out, dtype=np.float32).reshape(-1)
    return [j for j, r in enumerate(refs) if np.array_equal(a, np.asarray(r, np.float32).reshape(-1))]


def ambiguous_pairs(refs):
    """Reference pairs no output could be attributed between: exact duplicates."""
    return [(i, j) for i in range(len(refs)) for j in range(i + 1, len(refs)) if match(refs[i], [refs[j]])]


def tolerance_ambiguous_pairs(refs, atol, rtol):
    """How many reference pairs the harness tolerance could not separate (why attribution is exact)."""
    return sum(np.allclose(refs[i], refs[j], atol=atol, rtol=rtol) or np.allclose(refs[j], refs[i], atol=atol, rtol=rtol)
               for i in range(len(refs)) for j in range(i + 1, len(refs)))


def split_frame_ids(result, get_frame_id):
    """(outputs, frame ids): with get_frame_id the trailing non-array elements are ids."""
    if result is None or not get_frame_id:
        return result, None
    result = list(result)
    n = len(result)
    while n and not isinstance(result[n - 1], np.ndarray):
        n -= 1
    ids = []
    for v in result[n:]:
        try:
            ids.append(int(v))
        except (TypeError, ValueError):
            ids.append(repr(v))
    return result[:n], ids


def describe(outputs):
    if outputs is None:
        return {'kind': 'none'}
    arrays = [np.asarray(o) for o in outputs]
    return {'kind': 'outputs', 'n_outputs': len(arrays), 'shapes': [list(a.shape) for a in arrays],
            'dtypes': [str(a.dtype) for a in arrays],
            'all_zero': bool(arrays) and all(not np.any(a) for a in arrays),
            'finite': all(np.isfinite(a).all() for a in arrays if a.dtype.kind == 'f'),
            'values': [a.reshape(-1).tolist() for a in arrays]}


class PhaseTimer:
    """Times the runtime's run() and get_outputs() inside inference(), when the
    runtime object accepts instance attributes (a compiled class may not)."""
    PHASES = ('run', 'get_outputs')

    def __init__(self, rt):
        self.last, self.available, self.note = {}, False, None
        runtime = getattr(rt, 'rknn_runtime', None)
        if runtime is None:
            self.note = 'RKNNLite has no rknn_runtime attribute'
            return
        try:
            for name in self.PHASES:
                setattr(runtime, name, self._wrap(name, getattr(runtime, name)))
            self.available = True
        except (AttributeError, TypeError) as e:
            self.note = f'cannot wrap runtime methods: {e}'

    def _wrap(self, name, fn):
        def timed(*a, **kw):
            t0 = time.perf_counter_ns()
            try:
                return fn(*a, **kw)
            finally:
                self.last[f'{name}_ns'] = time.perf_counter_ns() - t0
        return timed

    def take(self):
        out, self.last = self.last, {}
        return out


def run_pass(rknnlite_cls, model, probe_inputs, refs, *, async_mode, get_frame_id, flush_input=None,
             flush_calls=0, core_mask=None, gap_s=0.0):
    """One fresh context: one probe call per input in order, then flush_calls on flush_input."""
    rt = rknnlite_cls()
    ret = rt.load_rknn(model)
    if ret != 0:
        raise RuntimeError(f'load_rknn: {ret}')
    kw = {'async_mode': async_mode}
    if core_mask is not None:
        kw['core_mask'] = getattr(rknnlite_cls, f'NPU_CORE_{core_mask.upper()}')
    init_ret = rt.init_runtime(**kw)
    rec = {'async_mode': async_mode, 'get_frame_id': get_frame_id, 'core_mask_requested': core_mask,
           'gap_s': gap_s, 'init_runtime_ret': init_ret, 'calls': []}
    if init_ret != 0:
        rt.release()
        return rec
    timer = PhaseTimer(rt)
    rec['phase_split'] = {'available': timer.available, 'note': timer.note}
    k = len(probe_inputs)
    inputs = list(probe_inputs) + ([flush_input] if flush_calls else [])
    schedule = [(i, 'probe') for i in range(k)] + [(k, 'flush')] * flush_calls
    try:
        for call, (i, role) in enumerate(schedule):
            if gap_s and call:
                time.sleep(gap_s)
            t0 = time.perf_counter_ns()
            result = rt.inference(inputs=[inputs[i]], data_format=['nchw'], get_frame_id=get_frame_id)
            t1 = time.perf_counter_ns()
            phases = timer.take()
            outputs, ids = split_frame_ids(result, get_frame_id)
            d = describe(outputs)
            row = {'call': call, 'role': role, 'input_index': i, 'wall_ns': t1 - t0, **phases, **d,
                   'frame_ids': ids}
            if d['kind'] == 'outputs' and d['n_outputs'] == 1:
                row['matches'] = match(outputs[0], refs)
            rec['calls'].append(row)
    finally:
        rt.release()
    return rec


def unique(row):
    m = row.get('matches') or []
    return m[0] if len(m) == 1 else None


def summarize(rec, k):
    """What a pass shows: first call, lag distribution, frame-id pairing, flush, wall times."""
    calls = rec['calls']
    if not calls:
        return {'ran': False, 'init_runtime_ret': rec['init_runtime_ret']}
    src = {c['call']: unique(c) for c in calls}   # the one input each output is attributed to, or None
    probe = [c for c in calls if c['role'] == 'probe']
    lags = Counter(c['call'] - src[c['call']] for c in probe if src[c['call']] is not None)
    unattributed = [c['call'] for c in probe if src[c['call']] is None]
    # ids are [get_outputs id, run id]; output pairing only for probe inputs (flush inputs repeat)
    ids = [c for c in calls if c['frame_ids'] and all(isinstance(v, int) for v in c['frame_ids'])]
    fid_vs_output = Counter(c['frame_ids'][0] - src[c['call']] for c in ids
                            if src[c['call']] is not None and src[c['call']] < k)
    fid_vs_call = Counter(c['frame_ids'][-1] - c['call'] for c in ids)
    distinct_ids = sorted({v for c in ids for v in c['frame_ids']})
    # depth d: every probe call from d on returns exactly input (call - d), and calls 0..d-1 return none of them
    depth = None
    if len(lags) == 1:
        d = next(iter(lags))
        if d >= 0 and unattributed == list(range(d)) and len(probe) - d == sum(lags.values()):
            depth = d
    last_out = next((c['call'] for c in calls if src[c['call']] == k - 1), None)
    flush = {'last_probe_output_at_call': last_out,
             'extra_calls_needed': None if last_out is None else last_out - (k - 1),
             'extra_call_wall_ns': [] if last_out is None else
             [c['wall_ns'] for c in calls if c['role'] == 'flush' and c['call'] <= last_out]}

    def stats(key, rows):
        v = [c[key] / 1000 for c in rows if key in c]
        return {'n': len(v), **({k_: round(x, 1) for k_, x in percentiles(v).items()} if v else {})}
    steady = probe[1:]   # first call carries one-off setup; excluded, and n says so
    first = calls[0]
    return {'ran': True, 'init_runtime_ret': rec['init_runtime_ret'],
            'first_call': {k_: first.get(k_) for k_ in ('kind', 'all_zero', 'finite', 'matches', 'frame_ids', 'values')},
            'lags': dict(sorted(lags.items())), 'unattributed_probe_calls': unattributed, 'depth': depth,
            'distinct_frame_ids': distinct_ids[:10], 'n_distinct_frame_ids': len(distinct_ids),
            'output_frame_id_minus_output_index': dict(fid_vs_output),
            'run_frame_id_minus_call_index': dict(fid_vs_call),
            'flush': flush,
            'wall_us_calls_1_to_k-1': stats('wall_ns', steady),
            'run_us_calls_1_to_k-1': stats('run_ns', steady),
            'get_outputs_us_calls_1_to_k-1': stats('get_outputs_ns', steady)}


def verdict(summaries):
    """One label from every async pass that ran; disagreement is itself the finding."""
    labels = set()
    for s in summaries:
        if not s.get('ran'):
            labels.add('NOT RUN (init_runtime failed)')
        elif s['depth'] == 0:
            labels.add('NO-OP (each call returns its own input\'s output)')
        elif s['depth'] is not None:
            labels.add(f"LAGGED PIPELINE (depth {s['depth']})")
        else:
            labels.add('SOMETHING ELSE')
    return labels.pop() if len(labels) == 1 else 'INCONSISTENT ACROSS PASSES: ' + '; '.join(sorted(labels))


PASSES = (
    ('sync', dict(async_mode=False, get_frame_id=False)),
    ('sync_frame_id', dict(async_mode=False, get_frame_id=True)),
    ('async_frame_id', dict(async_mode=True, get_frame_id=True)),
    ('async_frame_id_gap', dict(async_mode=True, get_frame_id=True, gap_s=0.02)),
    ('async_no_frame_id', dict(async_mode=True, get_frame_id=False)),
    ('async_frame_id_core_mask', dict(async_mode=True, get_frame_id=True, core_mask='0')),
    ('sync_core_mask', dict(async_mode=False, get_frame_id=False, core_mask='0')),
)


def probe(rknnlite_cls, model, base, reference, k=32, seed=21, flush_calls=3,
          atol=RKNN_DEFAULT_ATOL, rtol=RKNN_DEFAULT_RTOL):
    inputs = make_inputs(base, k, seed)
    # references: a sync pass over every input, the flush input included
    ref_pass = run_pass(rknnlite_cls, model, inputs, [], async_mode=False, get_frame_id=False)
    if ref_pass['init_runtime_ret'] != 0 or any(c['kind'] != 'outputs' or c['n_outputs'] != 1 for c in ref_pass['calls']):
        raise RuntimeError('sync reference pass failed or the model is not single-output')
    refs = [np.asarray(c['values'][0], dtype=np.float32) for c in ref_pass['calls']]
    out = {'schema': SCHEMA, 'k': k, 'seed': seed, 'flush_calls': flush_calls, 'atol': atol, 'rtol': rtol,
           'stored_reference_match': bool(np.allclose(refs[0], np.asarray(reference, np.float32).reshape(-1),
                                                       atol=atol, rtol=rtol)),
           'attribution': 'bit-exact equality to the sync reference',
           'ambiguous_reference_pairs': ambiguous_pairs(refs),
           'tolerance_ambiguous_reference_pairs': tolerance_ambiguous_pairs(refs, atol, rtol),
           'passes': {}, 'summaries': {}}
    for name, kw in PASSES:
        rec = run_pass(rknnlite_cls, model, inputs[:-1], refs, flush_input=inputs[-1], flush_calls=flush_calls, **kw)
        out['passes'][name] = rec
        out['summaries'][name] = summarize(rec, k)
    out['sync_control_depth_0'] = all(s.get('depth') == 0 for n, s in out['summaries'].items() if n.startswith('sync'))
    out['verdict'] = verdict([s for n, s in out['summaries'].items() if n.startswith('async')])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', default='artifacts/small_cnn_rk3576.rknn')
    ap.add_argument('--input', default='artifacts/input.npy')
    ap.add_argument('--reference', default='artifacts/reference.npy')
    ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--flush-calls', type=int, default=3)
    ap.add_argument('--out', default='results_rknn_async_probe/probe.json')
    a = ap.parse_args()
    from rknnlite.api import RKNNLite
    try:
        from importlib.metadata import version
        rt_version = version('rknn-toolkit-lite2')
    except Exception:
        rt_version = None
    result = probe(RKNNLite, a.model, np.load(a.input), np.load(a.reference), a.k, a.seed, a.flush_calls)
    result['provenance'] = {**git_provenance(), 'runtime': 'rknn-toolkit-lite2', 'runtime_version': rt_version,
                            'runtime_library': mapped_runtime_library(),
                            'model_sha256': sha(a.model), 'input_sha256': sha(a.input),
                            'reference_sha256': sha(a.reference),
                            'clock': 'time.perf_counter_ns (CLOCK_MONOTONIC); host call boundaries only'}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({'verdict': result['verdict'], 'stored_reference_match': result['stored_reference_match'],
                      'ambiguous_reference_pairs': result['ambiguous_reference_pairs'],
                      'tolerance_ambiguous_reference_pairs': result['tolerance_ambiguous_reference_pairs'],
                      'summaries': result['summaries']}, indent=1))
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
