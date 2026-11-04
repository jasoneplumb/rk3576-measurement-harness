#!/usr/bin/env python3
"""Two-context NPU overlap experiment (handoff G3, issue #13). Board-only.

Research question: can independent RKNN contexts requested on distinct RK3576
NPU cores overlap in execution, and how does that affect throughput/latency?

Claims discipline (from the handoff, binding here):
- Host-observed overlap is NOT evidence of device-side parallelism.
- Near-2x throughput scaling is a clue, not proof of core-level simultaneity.
- Requested core masks may be silently substituted by the runtime; the
  accepted mask is not queryable, so only requested masks are recorded.
- Each worker thread owns its own RKNNLite context; a context is never shared
  across threads. Whether concurrent host calls can overlap at all also
  depends on the runtime releasing the GIL — observed, not assumed.

Arms (plans/EXPERIMENTS.md): 1 ctx@core0; 2 ctx@core1; 3 two ctx on separate
cores; 4 one ctx requesting both cores; 5 control: two ctx on the SAME core
(distinguishes host concurrency from device concurrency). Arm order is
randomized per repeat with a recorded seed.

Execution modes (#25), recorded as configuration.execution_mode:
- threads (default, the mode of the recorded #13/#17 baselines): one worker
  thread per context in this interpreter;
- processes (--processes): one Python process per context, each with its
  own interpreter and RKNNLite context, warmed up, then released together
  by a stdin barrier (process_parallel_experiment.run_python_execution, the
  #18 engine). Each process writes a requests.jsonl shard; the parent merges
  them into the same requests.jsonl, so analysis is mode-agnostic. All
  processes' perf_counter_ns must be CLOCK_MONOTONIC (one host namespace).
Submission (#48), recorded as configuration.submission, orthogonal to the
execution mode: blocking (default; submit, wait and collect are one call) or
--nonblocking (ORT only: session.run_async, one request in flight per
context, completion observed in the runtime's callback; RKNNLite's
async_mode is a no-op, #21). Every request walks engine.advance's states in run_one().
--cpus pins this process (and every worker it starts) before any context
loads, verified via Cpus_allowed_list. --record-placement (#44) reads each
worker's CPU and the CPU/DDR/NPU frequencies just before and just after every
call (benchmark.Placement), in both modes, outside the timed interval.

Outputs in --out: run.json, requests.jsonl, analysis.json (processes mode
also logs/ with each worker's shard, identity and stdout). analysis.json is
reproducible from requests.jsonl via --reanalyze.
"""
import argparse
import json
import os
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import benchmark
import engine

ARMS = {
    'arm1_core0': ['0'],
    'arm2_core1': ['1'],
    'arm3_core0_core1': ['0', '1'],
    'arm4_core0_1': ['0_1'],
    'arm5_core0_core0_control': ['0', '0'],
}
IDENTITY = ('runtime', 'runtime_version', 'runtime_library')   # must be uniform across contexts
BACKENDS = ('rknn', 'ort')
BACKEND_FIELDS = ('backend_t_start_us', 'backend_dur_us')
# ORT (#15): every core mask is rejected, so these arm pairs are the same condition (A/A checks)
AA_PAIRS = {'arm2_vs_arm1': ('arm2_core1', 'arm1_core0'), 'arm4_vs_arm1': ('arm4_core0_1', 'arm1_core0'),
            'arm5_vs_arm3': ('arm5_core0_core0_control', 'arm3_core0_core1')}


COMPLETION_TIMEOUT_S = 60                         # a request that never completes fails the arm


def make_backend(a, mask, profile_prefix=None):
    """One context of the selected backend (#15). ORT runs on the CPU: the
    NPU core mask is a rejected capability, never applied. profile_prefix
    turns on ORT's profiler (backend-namespace timestamps). --nonblocking
    (#48) gives an ORT context run_async submission."""
    if getattr(a, 'backend', 'rknn') == 'ort':
        return benchmark.OrtBackend(a.model, profile_prefix=profile_prefix,
                                    nonblocking=getattr(a, 'nonblocking', False))
    return benchmark.RknnBackend(a.model, mask)


def backend_args_error(a):
    """Why a backend/flag combination cannot run, or None. Shared by every
    entry point that accepts --backend-timestamps (#15) or --nonblocking (#48)."""
    if getattr(a, 'backend_timestamps', False) and getattr(a, 'backend', 'rknn') != 'ort':
        return '--backend-timestamps: RKNNLite exposes no request timestamps (ort only)'
    if getattr(a, 'nonblocking', False) and getattr(a, 'backend', 'rknn') != 'ort':
        return '--nonblocking: RKNNLite async_mode is a no-op, rknn_run always blocks (#21); ort only'
    return None


def run_one(backend, x, nonblocking):
    """One request through the engine's request states, in either submission
    mode. Returns (output, boundaries): engine-namespace integer ns.
    - blocking: submit, wait and collect are one call; t_submit_ns and
      t_complete_ns are that call's start and return.
    - non-blocking (#48): t_submit_ns just before the handoff,
      t_submit_return_ns when the handoff call returns, t_complete_ns when
      completion is observed (stamped first thing in the runtime's callback,
      on its thread), t_collected_ns when this thread has taken the output.
    None of these is a device event, and no device event is derived from them."""
    state = engine.advance('created', 'prepared')     # the caller's input is already prepared
    if not nonblocking:
        t0 = time.perf_counter_ns()
        out = backend.infer(x)                          # submit, wait and collect: one call
        t1 = time.perf_counter_ns()
        for s in ('submitted', 'completed', 'collected'):
            state = engine.advance(state, s)
        return out, {'t_submit_ns': t0, 't_complete_ns': t1}
    t0 = time.perf_counter_ns()
    req = backend.submit(x)
    t_ret = time.perf_counter_ns()
    state = engine.advance(state, 'submitted')
    if not req.done.wait(COMPLETION_TIMEOUT_S):
        engine.advance(state, 'error')
        raise RuntimeError(f'request never completed within {COMPLETION_TIMEOUT_S} s')
    if req.error:
        engine.advance(state, 'error')
        raise RuntimeError(f'request failed in the runtime: {req.error}')
    state = engine.advance(state, 'completed')
    out = engine.single_output(req.outputs)
    t_col = time.perf_counter_ns()
    engine.advance(state, 'collected')
    return out, {'t_submit_ns': t0, 't_submit_return_ns': t_ret, 't_complete_ns': req.t_complete_ns,
                 't_collected_ns': t_col}


def backend_clock(name, timestamps):
    """The backend namespace's declaration for run.json clocks."""
    if name == 'ort' and timestamps:
        return {'namespace': 'ort_profiler:<context_id>', 'scope': 'context',
                'epoch': "each context's ORT profiling start (its InferenceSession's creation)",
                'source': 'onnxruntime profiler, Session/model_run events', 'unit': 'us',
                'sync': 'unsynchronized', 'fields': list(BACKEND_FIELDS)}
    note = 'RKNNLite exposes no request timestamps' if name == 'rknn' else 'ORT profiler not enabled'
    return {'namespace': name, 'unit': None, 'sync': 'unavailable', 'fields': [], 'note': note}


def attach_backend_times(rows, events, warmup):
    """Puts a context's profiler events on its measured rows, in call order.
    The profiler saw warm-up + measured calls exactly; anything else is an
    error, never a best-effort alignment."""
    if len(events) != warmup + len(rows):
        raise RuntimeError(f'{len(events)} profiler events for {warmup} warm-up + {len(rows)} measured calls')
    for r, (ts, dur) in zip(rows, events[warmup:]):
        r['backend_t_start_us'], r['backend_dur_us'] = ts, dur
    return rows


def worker(ctx_id, backend, x, ref, n, atol, rtol, barrier, out, placement=None, nonblocking=False):
    """Measured stream for one context. Validation happens after the loop so
    throughput is not inflated by host-side checking inside the stream.
    placement (a benchmark.Placement, optional, #44) is read just before and
    just after each call: outside the t_submit..t_complete interval, so
    latency_us is unaffected, but between the stream's calls, so the arm's
    host window (throughput) carries the probe cost.
    Exceptions are captured, never swallowed: Thread.join() does not re-raise,
    and a missing context would silently distort every arm comparison. The
    barrier wait is bounded so one crashed worker breaks the barrier for all
    instead of deadlocking the arm."""
    try:
        barrier.wait(timeout=60)
        recs = []
        for seq in range(n):
            before = placement() if placement else None     # outside t_submit..t_complete
            actual, t = run_one(backend, x, nonblocking)
            after = placement() if placement else None      # outside t_submit..t_complete
            recs.append((seq, t, before, after, np.asarray(actual, dtype=np.float32).reshape(-1)))
        out[ctx_id] = {'error': None, 'rows': [
            {'context_id': ctx_id, 'seq': seq, **t,
             'latency_us': (t['t_complete_ns'] - t['t_submit_ns']) / 1000, **benchmark.evaluate(flat, ref, atol, rtol),
             **({f'{k}_before': v for k, v in before.items()} if before else {}),
             **({f'{k}_after': v for k, v in after.items()} if after else {})}
            for seq, t, before, after, flat in recs]}
    except Exception as e:
        out[ctx_id] = {'error': f'{type(e).__name__}: {e}', 'rows': []}


def overlap_stats(rows):
    """Host-observed overlap: fraction of the experiment window during which
    requests from >=2 distinct contexts are simultaneously in flight."""
    if not rows:
        return {'overlap_ns': 0, 'window_ns': 0, 'overlap_fraction': None}
    events = []
    for r in rows:
        events.append((r['t_submit_ns'], 1, r['context_id']))
        events.append((r['t_complete_ns'], -1, r['context_id']))
    events.sort()
    window = max(r['t_complete_ns'] for r in rows) - min(r['t_submit_ns'] for r in rows)
    inflight = {}
    overlap = 0
    last = None
    for t, delta, ctx in events:
        if last is not None and sum(1 for v in inflight.values() if v > 0) >= 2:
            overlap += t - last
        inflight[ctx] = inflight.get(ctx, 0) + delta
        last = t
    return {'overlap_ns': overlap, 'window_ns': window,
            'overlap_fraction': overlap / window if window > 0 else None}


def latency_stats(latencies_us):
    a = np.asarray(latencies_us, dtype=np.float64)
    return {'p50_us': float(np.percentile(a, 50)), 'p95_us': float(np.percentile(a, 95)),
            'p99_us': float(np.percentile(a, 99)), 'mean_us': float(np.mean(a)),
            'count': int(a.size)}


def arm_metrics(rows):
    """Derived metrics for one arm execution; pure function of request rows."""
    window_ns = max(r['t_complete_ns'] for r in rows) - min(r['t_submit_ns'] for r in rows)
    validated = [r for r in rows if r['correct']]
    contexts = sorted({r['context_id'] for r in rows})
    per_ctx = {c: latency_stats([r['latency_us'] for r in rows if r['context_id'] == c])
               for c in contexts}
    ctx_counts = [sum(1 for r in validated if r['context_id'] == c) for c in contexts]
    metrics = {
        'window_s': window_ns / 1e9,
        'throughput_rps': len(validated) / (window_ns / 1e9) if window_ns > 0 else None,
        'all_correct': len(validated) == len(rows),
        'validated': len(validated), 'total': len(rows),
        'per_context': per_ctx,
        'fairness': (min(ctx_counts) / max(ctx_counts)) if len(contexts) > 1 and max(ctx_counts) > 0 else None,
    }
    if len(contexts) > 1:
        metrics['host_observed_overlap'] = overlap_stats(rows)
    return metrics


def analyze(all_rows, config):
    """analysis.json content, reproducible from requests.jsonl + config."""
    by_arm = {}
    for arm in config['arms']:
        arm_rows = [r for r in all_rows if r['arm'] == arm]
        repeats = sorted({r['repeat'] for r in arm_rows})
        reps = [arm_metrics([r for r in arm_rows if r['repeat'] == rep]) for rep in repeats]
        by_arm[arm] = {
            'repeats': reps,
            'median_throughput_rps': float(np.median([m['throughput_rps'] for m in reps])),
            'median_p50_us': float(np.median(
                [c['p50_us'] for m in reps for c in m['per_context'].values()])),
            'all_correct': all(m['all_correct'] for m in reps),
        }
    t = {a: by_arm[a]['median_throughput_rps'] for a in by_arm}
    if config.get('backend') == 'ort':
        return ort_analysis(all_rows, config, by_arm, t)
    base = t.get('arm1_core0')
    def ratio(arm):
        v = t.get(arm)
        return (v / base) if (base and v is not None) else None
    comparisons = {
        'scaling_2ctx_separate_cores_vs_1ctx': ratio('arm3_core0_core1'),
        'scaling_2ctx_same_core_control_vs_1ctx': ratio('arm5_core0_core0_control'),
        'scaling_1ctx_dual_mask_vs_1ctx': ratio('arm4_core0_1'),
        'core1_vs_core0': ratio('arm2_core1'),
    }
    return {
        'per_arm': by_arm,
        'comparisons': comparisons,
        'interpretation': [
            'All quantities are host-observed; none are device-side evidence.',
            'A separate-cores scaling exceeding the same-core control suggests, '
            'but does not prove, device-side concurrency across NPU cores.',
            'Requested core masks may have been substituted silently by the '
            'runtime; accepted masks are not queryable (G0 finding).',
            'Overlap of host call intervals also requires the runtime to '
            'release the GIL; a scaling near 1.0 in ALL two-context arms '
            'would be consistent with GIL serialization.',
        ],
        'evidence_strength': 'host-observed only; no device counters or traces',
    }


def ort_analysis(all_rows, config, by_arm, t):
    """ORT contexts (#15): core masks were rejected, so the arm matrix holds
    two conditions (one and two contexts); A/A pairs must agree. Profiler
    durations stay in their own namespace, never combined with engine time."""
    out = {'per_arm': by_arm,
           'comparisons': {'scaling_2ctx_vs_1ctx': (t['arm3_core0_core1'] / t['arm1_core0']
                                                     if t.get('arm1_core0') and 'arm3_core0_core1' in t else None),
                           'aa_consistency': {k: (t[x] / t[y] if t.get(y) and x in t else None)
                                              for k, (x, y) in AA_PAIRS.items()}},
           'interpretation': [
               'ORT CPU execution provider: host or board CPU work, never NPU performance.',
               'NPU core masks were rejected (not applicable), so arms 1/2/4 are one condition (one '
               'context) and arms 3/5 another (two contexts); aa_consistency compares them.',
               'Throughput and latency are engine-namespace (host CLOCK_MONOTONIC) quantities.'],
           'evidence_strength': 'host-observed only'}
    if all(k in r for r in all_rows for k in BACKEND_FIELDS):
        out['backend_namespace'] = {
            'label': 'ORT profiler model_run durations, per-context profiler clock (us); not engine time',
            'median_backend_dur_us': {arm: float(np.median([r['backend_dur_us'] for r in all_rows if r['arm'] == arm]))
                                      for arm in config['arms']}}
    return out


def run_thread_execution(a, masks, x, ref, workdir):
    """One arm execution in this interpreter: a context per mask, warmed up
    in turn, then one worker thread each behind a barrier. Returns (rows,
    every context's identity and capabilities)."""
    ids = [f'ctx{i}_core{m}' for i, m in enumerate(masks)]
    profiles = [Path(workdir) / c / 'ort_profile' for c in ids] if a.backend_timestamps else [None] * len(ids)
    for prof in filter(None, profiles):
        prof.parent.mkdir(parents=True, exist_ok=True)
    backends = [make_backend(a, m, prof) for m, prof in zip(masks, profiles)]
    contexts = [{'context_id': c, **{k: getattr(b, k, None) for k in IDENTITY},
                 'capabilities': b.capabilities(m, a.backend_timestamps)} for c, b, m in zip(ids, backends, masks)]
    # one probe for all workers: /proc/thread-self resolves per calling thread
    placement = benchmark.Placement() if a.record_placement else None
    try:
        for b in backends:
            for _ in range(a.warmup):
                run_one(b, x, a.nonblocking)                # warm-up uses the measured submission path
        barrier = threading.Barrier(len(backends))
        results = {}
        threads = [threading.Thread(target=worker,
                                    args=(c, b, x, ref, a.requests, a.atol, a.rtol, barrier, results, placement,
                                          a.nonblocking))
                   for c, b in zip(ids, backends)]
        for th in threads: th.start()
        for th in threads: th.join()
        errors = {c: v['error'] for c, v in results.items() if v['error']}
        if errors or len(results) != len(backends):
            raise RuntimeError(f'worker errors {errors or "(missing worker results)"}')
        if a.backend_timestamps:
            for c, b, ctx in zip(ids, backends, contexts):
                ctx['profile_file'], events = b.profile_events()
                attach_backend_times(results[c]['rows'], events, a.warmup)
    finally:
        for b in backends: b.close()
    return [r for c in ids for r in results[c]['rows']], contexts


def run_process_execution(a, masks, workdir, cpus):
    """One arm execution with a process per context (the #18 engine; its
    workers run worker() above). Every worker must have inherited the
    verified affinity cpus (None: not requested). Returns (rows, process
    records)."""
    from process_parallel_experiment import run_python_execution
    records, rows = run_python_execution(a, masks, workdir, a.timeout, ctx_prefix='ctx', id_key='context_id')
    stray = {r['proc_id']: r['cpus_allowed'] for r in records if cpus is not None and r['cpus_allowed'] != cpus}
    if stray:
        raise RuntimeError(f'worker affinity {stray} differs from the requested {cpus}')
    return rows, records


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='artifacts/small_cnn_rk3576.rknn')
    p.add_argument('--input', default='artifacts/input.npy')
    p.add_argument('--reference', default='artifacts/reference.npy')
    p.add_argument('--out', default='results_multicontext')
    p.add_argument('--requests', type=int, default=200)
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed', type=int, default=20261020)
    p.add_argument('--atol', type=float, default=benchmark.RKNN_DEFAULT_ATOL)
    p.add_argument('--rtol', type=float, default=benchmark.RKNN_DEFAULT_RTOL)
    p.add_argument('--reanalyze', action='store_true',
                   help='recompute analysis.json from existing requests.jsonl in --out')
    p.add_argument('--processes', action='store_true',
                   help='one Python process per context (#25); default: one thread per context')
    p.add_argument('--cpus', help='CPU affinity for this process and its workers (kernel cpu-list), verified')
    p.add_argument('--timeout', type=float, default=600, help='processes mode: per arm execution, seconds')
    p.add_argument('--backend', choices=BACKENDS, default='rknn',
                   help='rknn (NPU, RKNNLite; default) or ort (CPU ONNX Runtime contexts, #15)')
    p.add_argument('--backend-timestamps', action='store_true',
                   help='ort: record ORT profiler model_run times per request, in their own namespace')
    p.add_argument('--nonblocking', action='store_true',
                   help='ort: non-blocking submission via run_async, one request in flight per context (#48); '
                        'the context runs 2 intra-op threads (RunAsync requires a pool thread)')
    p.add_argument('--record-placement', action='store_true',
                   help="per request, outside the t_submit..t_complete interval: the worker thread's CPU, "
                        "its cpufreq policy's current frequency, and the DDR and NPU devfreq, before and "
                        'after the call (#44)')
    a = p.parse_args()
    out = Path(a.out)

    if a.reanalyze:
        rows = [json.loads(l) for l in (out / 'requests.jsonl').read_text().splitlines() if l.strip()]
        config = json.loads((out / 'run.json').read_text())['configuration']
        (out / 'analysis.json').write_text(json.dumps(analyze(rows, config), indent=2) + '\n')
        print(json.dumps(analyze(rows, config)['comparisons'], indent=2))
        return

    if backend_args_error(a):
        p.error(backend_args_error(a))
    cpus_requested, cpus_allowed = benchmark.pin(a)     # before any context or worker starts
    out.mkdir(parents=True, exist_ok=True)
    mode = 'processes' if a.processes else 'threads'
    submission = 'nonblocking' if a.nonblocking else 'blocking'
    x = np.load(a.input, allow_pickle=False).astype(np.float32)
    ref = np.asarray(np.load(a.reference, allow_pickle=False), dtype=np.float32).reshape(-1)
    config = {'arms': list(ARMS), 'arm_masks': ARMS, 'requests_per_context': a.requests,
              'warmup_per_context': a.warmup, 'repeats': a.repeats, 'seed': a.seed,
              'atol': a.atol, 'rtol': a.rtol, 'execution_mode': mode, 'submission': submission,
              'inflight_per_context': 1, 'backend': a.backend,
              'backend_timestamps': a.backend_timestamps, 'record_placement': a.record_placement}
    rng = random.Random(a.seed)
    all_rows, order_log, executions = [], [], []
    identities, capabilities = set(), {}
    load_pre = benchmark.loadavg()
    for repeat in range(a.repeats):
        order = list(ARMS)
        rng.shuffle(order)
        order_log.append(order)
        for arm in order:
            try:
                workdir = out / 'logs' / f'r{repeat}_{arm}'
                if a.processes:
                    rows, contexts = run_process_execution(a, ARMS[arm], workdir, cpus_requested)
                    executions.append({'arm': arm, 'repeat': repeat, 'processes': contexts})
                else:
                    rows, contexts = run_thread_execution(a, ARMS[arm], x, ref, workdir)
                identities |= {json.dumps({k: c[k] for k in IDENTITY}, sort_keys=True) for c in contexts}
                capabilities.setdefault(arm, set()).add(json.dumps([c['capabilities'] for c in contexts]))
            except (RuntimeError, SystemExit) as e:
                raise SystemExit(f'FAIL: {arm} repeat {repeat}: {e} — experiment aborted, '
                                 'partial evidence not written')
            all_rows += [{'arm': arm, 'repeat': repeat, **r} for r in rows]
            print(f'repeat {repeat} {arm}: done', flush=True)
    load_post = benchmark.loadavg()
    if len(identities) != 1:
        raise SystemExit(f'FAIL: loaded runtime not uniform across contexts: {sorted(identities)}')
    backend_identity = json.loads(identities.pop())
    if any(len(v) != 1 for v in capabilities.values()):
        raise SystemExit('FAIL: negotiated capabilities differ between repeats of an arm')

    run = {'schema_version': 'multicontext-0.5',  # 0.2: execution_mode, executions, cpus; 0.3: clocks,
           # capabilities, backend; 0.4: per-request placement (--record-placement, #44); 0.5: submission,
           # inflight_per_context, non-blocking boundaries t_submit_return_ns / t_collected_ns (#48)
           'utc': datetime.now(timezone.utc).isoformat(),
           'run_id': uuid.uuid4().hex,
           **benchmark.git_provenance(),
           'backend': backend_identity,
           'container_image': os.environ.get('CONTAINER_IMAGE'),
           'container_image_id': os.environ.get('CONTAINER_IMAGE_ID') or None,
           'host': benchmark.host_provenance(),
           'resolved_packages': benchmark.resolved_packages(),
           'loadavg_pre': load_pre, 'loadavg_post': load_post,
           'model_file': a.model, 'model_sha256': benchmark.sha(a.model),
           'input_sha256': benchmark.sha(a.input), 'reference_sha256': benchmark.sha(a.reference),
           'clock': 'time.perf_counter_ns',
           'clock_info': str(time.get_clock_info('perf_counter')),
           'clocks': {'engine': engine.engine_clock(engine.NONBLOCKING_FIELDS if a.nonblocking else ()),
                      'backend': backend_clock(a.backend, a.backend_timestamps)},
           'capabilities': {
               'run': [engine.capability('cpu_affinity', cpus_requested, cpus_allowed if cpus_requested else None),
                       engine.capability('submission_mode', mode, mode),
                       engine.capability('submission', submission, submission),
                       engine.capability('engine_timestamps', True, 'engine')],
               'per_arm_contexts': {arm: json.loads(v.pop()) for arm, v in capabilities.items()}},
           'arm_order_per_repeat': order_log,
           'configuration': config,
           'cpus_requested': cpus_requested, 'cpus_allowed': cpus_allowed,
           'executions': executions if a.processes else None,
           'coverage': {
               'request_latency': ('host wall time, submit..complete per request'
                                   + ('; includes ORT profiler bookkeeping (--backend-timestamps), so not a '
                                      'timing baseline' if a.backend_timestamps else '')
                                   + ('; non-blocking: complete = completion observed in the run_async '
                                      'callback; contexts run 2 intra-op threads, so NOT comparable with '
                                      'blocking (1-thread) runs' if a.nonblocking else '')),
               'submission': ('non-blocking (run_async), one request in flight per context; boundaries '
                              't_submit_ns, t_submit_return_ns, t_complete_ns (callback), t_collected_ns, '
                              'all engine namespace; no device event recorded or derived' if a.nonblocking
                              else 'blocking: submit, wait and collect are one call'),
               'host_observed_overlap': 'derived from host request intervals',
               'cpu_placement': ("per request: the worker thread's CPU before and after the call, read "
                                 'outside the t_submit..t_complete interval; migration inside the call '
                                 'is not observed' if a.record_placement else 'NOT recorded'),
               'cpu_ddr_npu_frequency': ("per request: that CPU policy's scaling_cur_freq and the DDR/NPU "
                                         'devfreq cur_freq before and after the call (governors '
                                         'uncontrolled, recorded, never set)'
                                         if a.record_placement else 'NOT recorded'),
               **({'device_core_execution': 'NOT observed', 'accepted_core_mask': 'NOT exposed by runtime (G0)',
                   'backend_timestamps': 'NOT available (RKNNLite exposes none)'} if a.backend == 'rknn' else
                  {'npu_execution': 'not applicable: ORT CPU contexts; NOT NPU performance',
                   'accepted_core_mask': 'not applicable: every core-mask request rejected (CPU EP)',
                   'backend_timestamps': ('ORT profiler model_run times, per-context epoch, own namespace'
                                          if a.backend_timestamps else 'NOT recorded')}),
               'gil_serialization': ('not applicable: one interpreter per context' if a.processes
                                     else 'NOT independently measured')},
           'notes': [
               'core masks are REQUESTED values; the runtime may substitute '
               'silently and exposes no accepted-mask query (G0)',
               't_*_ns are engine-namespace (host CLOCK_MONOTONIC); backend-namespace fields, '
               'where present, are declared in clocks and never combined with engine time; '
               'no device timestamps are recorded or implied',
               'per-request validation runs after each context stream '
               'completes, outside submit..complete windows and outside the '
               'throughput window boundaries it measures']
           + (['--record-placement probes sit between measured calls: latency_us is '
               'unaffected, but each arm execution\'s host window (throughput) includes '
               'the probe cost'] if a.record_placement else [])}
    (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    (out / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in all_rows))
    analysis = analyze(all_rows, config)
    (out / 'analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
    print(json.dumps({'comparisons': analysis['comparisons'],
                      'all_correct': all(r['correct'] for r in all_rows),
                      'sample_count': len(all_rows)}, indent=2))
    if not all(r['correct'] for r in all_rows):
        raise SystemExit('FAIL: some requests failed validation; see requests.jsonl')


if __name__ == '__main__':
    main()
