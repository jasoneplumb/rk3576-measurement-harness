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
--cpus pins this process (and every worker it starts) before any context
loads, verified via Cpus_allowed_list.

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

ARMS = {
    'arm1_core0': ['0'],
    'arm2_core1': ['1'],
    'arm3_core0_core1': ['0', '1'],
    'arm4_core0_1': ['0_1'],
    'arm5_core0_core0_control': ['0', '0'],
}
IDENTITY = ('runtime', 'runtime_version', 'runtime_library')   # must be uniform across contexts


def worker(ctx_id, backend, x, ref, n, atol, rtol, barrier, out):
    """Measured stream for one context. Validation happens after the loop so
    throughput is not inflated by host-side checking inside the stream.
    Exceptions are captured, never swallowed: Thread.join() does not re-raise,
    and a missing context would silently distort every arm comparison. The
    barrier wait is bounded so one crashed worker breaks the barrier for all
    instead of deadlocking the arm."""
    try:
        barrier.wait(timeout=60)
        recs = []
        for seq in range(n):
            t0 = time.perf_counter_ns()
            actual = backend.infer(x)
            t1 = time.perf_counter_ns()
            recs.append((seq, t0, t1, np.asarray(actual, dtype=np.float32).reshape(-1)))
        out[ctx_id] = {'error': None, 'rows': [
            {'context_id': ctx_id, 'seq': seq, 't_submit_ns': t0, 't_complete_ns': t1,
             'latency_us': (t1 - t0) / 1000, **benchmark.evaluate(flat, ref, atol, rtol)}
            for seq, t0, t1, flat in recs]}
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


def run_thread_execution(a, masks, x, ref):
    """One arm execution in this interpreter: a context per mask, warmed up
    in turn, then one worker thread each behind a barrier. Returns (rows,
    the identity of every context)."""
    backends = [benchmark.RknnBackend(a.model, m) for m in masks]
    identities = [{k: getattr(b, k, None) for k in IDENTITY} for b in backends]
    try:
        for b in backends:
            for _ in range(a.warmup):
                b.infer(x)
        barrier = threading.Barrier(len(backends))
        results = {}
        threads = [threading.Thread(
            target=worker,
            args=(f'ctx{i}_core{m}', b, x, ref, a.requests, a.atol, a.rtol, barrier, results))
            for i, (b, m) in enumerate(zip(backends, masks))]
        for th in threads: th.start()
        for th in threads: th.join()
    finally:
        for b in backends: b.close()
    errors = {c: v['error'] for c, v in results.items() if v['error']}
    if errors or len(results) != len(backends):
        raise RuntimeError(f'worker errors {errors or "(missing worker results)"}')
    return [r for v in results.values() for r in v['rows']], identities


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
    a = p.parse_args()
    out = Path(a.out)

    if a.reanalyze:
        rows = [json.loads(l) for l in (out / 'requests.jsonl').read_text().splitlines() if l.strip()]
        config = json.loads((out / 'run.json').read_text())['configuration']
        (out / 'analysis.json').write_text(json.dumps(analyze(rows, config), indent=2) + '\n')
        print(json.dumps(analyze(rows, config)['comparisons'], indent=2))
        return

    cpus_requested, cpus_allowed = benchmark.pin(a)     # before any context or worker starts
    out.mkdir(parents=True, exist_ok=True)
    mode = 'processes' if a.processes else 'threads'
    x = np.load(a.input, allow_pickle=False).astype(np.float32)
    ref = np.asarray(np.load(a.reference, allow_pickle=False), dtype=np.float32).reshape(-1)
    config = {'arms': list(ARMS), 'arm_masks': ARMS, 'requests_per_context': a.requests,
              'warmup_per_context': a.warmup, 'repeats': a.repeats, 'seed': a.seed,
              'atol': a.atol, 'rtol': a.rtol, 'execution_mode': mode}
    rng = random.Random(a.seed)
    all_rows, order_log, executions = [], [], []
    identities = set()
    load_pre = benchmark.loadavg()
    for repeat in range(a.repeats):
        order = list(ARMS)
        rng.shuffle(order)
        order_log.append(order)
        for arm in order:
            try:
                if a.processes:
                    rows, records = run_process_execution(a, ARMS[arm], out / 'logs' / f'r{repeat}_{arm}',
                                                          cpus_requested)
                    executions.append({'arm': arm, 'repeat': repeat, 'processes': records})
                    identities |= {json.dumps({k: r[k] for k in IDENTITY}, sort_keys=True) for r in records}
                else:
                    rows, ids = run_thread_execution(a, ARMS[arm], x, ref)
                    identities |= {json.dumps(i, sort_keys=True) for i in ids}
            except (RuntimeError, SystemExit) as e:
                raise SystemExit(f'FAIL: {arm} repeat {repeat}: {e} — experiment aborted, '
                                 'partial evidence not written')
            all_rows += [{'arm': arm, 'repeat': repeat, **r} for r in rows]
            print(f'repeat {repeat} {arm}: done', flush=True)
    load_post = benchmark.loadavg()
    if len(identities) != 1:
        raise SystemExit(f'FAIL: loaded runtime not uniform across contexts: {sorted(identities)}')
    backend_identity = json.loads(identities.pop())

    run = {'schema_version': 'multicontext-0.2',  # 0.2: execution_mode, executions, cpus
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
           'arm_order_per_repeat': order_log,
           'configuration': config,
           'cpus_requested': cpus_requested, 'cpus_allowed': cpus_allowed,
           'executions': executions if a.processes else None,
           'coverage': {
               'request_latency': 'host wall time, submit..complete per request',
               'host_observed_overlap': 'derived from host request intervals',
               'device_core_execution': 'NOT observed',
               'accepted_core_mask': 'NOT exposed by runtime (G0)',
               'gil_serialization': ('not applicable: one interpreter per context' if a.processes
                                     else 'NOT independently measured')},
           'notes': [
               'core masks are REQUESTED values; the runtime may substitute '
               'silently and exposes no accepted-mask query (G0)',
               'timestamps are host engine-namespace only; no backend/device '
               'timestamps are recorded or implied',
               'per-request validation runs after each context stream '
               'completes, outside submit..complete windows and outside the '
               'throughput window boundaries it measures']}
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
