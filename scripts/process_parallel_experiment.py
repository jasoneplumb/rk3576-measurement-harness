#!/usr/bin/env python3
"""Process-level NPU core-pinning control (issue #18). Board-only.

Question: is the weak two-context scaling seen with threads
(docs/results-multicontext.md, hypothesis 4) caused by the shared Python
interpreter (GIL), or does the serialization live in the runtime/driver?
Every arm here runs each NPU context in its OWN PROCESS, so no interpreter
is shared.

Engines:
- vendor: the unmodified airockchip rknn_benchmark C++ binary
  (scripts/build_rknn_benchmark.sh). No Python in the submission path.
  Its per-call times measure rknn_run() only, on input set once before the
  loop (gettimeofday, printed in ms with 2 decimals). That is NOT the
  harness's inference call, so those numbers live in their own
  'vendor_self_reported' namespace and are never merged into benchmark.py
  tables. The orchestrator timestamps each line of output as it arrives
  (host CLOCK_MONOTONIC); throughput windows come from those times only.
- python: one Python process per context, each with its own RKNNLite
  context, running the exact measured loop of multicontext_experiment.worker.
  Workers load + warm up, report READY, then block until the orchestrator
  writes GO to every stdin (barrier start). time.perf_counter_ns is
  CLOCK_MONOTONIC on Linux (asserted per worker), so request timestamps from
  different processes share one host clock namespace.

Arms (process level): one process @ core 0 (baseline); two concurrent
processes @ cores 0+1; control: two concurrent processes both @ core 0.
Arm order is randomized per repeat with a recorded seed.

Claims discipline: host-observed only; core masks are REQUESTED values (the
runtime substitutes silently, G0); the separate-cores vs same-core-control
comparison is the finding; host overlap is not device-side parallelism.

Orchestration and analysis are stdlib-only (--reanalyze runs anywhere).
Recording provenance and the python engine's workers import benchmark.py
(NumPy), so live runs use the board venv's interpreter.
Outputs in --out: run.json, events.jsonl, analysis.json, logs/.
"""
import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ARMS = {
    'p1_core0': ['0'],
    'p2_core0_core1': ['0', '1'],
    'p2_core0_core0_control': ['0', '0'],
}
BASELINE, SEPARATE, CONTROL = 'p1_core0', 'p2_core0_core1', 'p2_core0_core0_control'
# rknn_core_mask values from rknn_api.h (v2.3.2): RKNN_NPU_CORE_0=1, RKNN_NPU_CORE_1=2
VENDOR_MASK = {'0': 1, '1': 2}
VENDOR_LINE = re.compile(r'^\s*(\d+): Elapse Time = ([\d.]+)ms, FPS = [\d.]+\s*$')
VENDOR_AVG = re.compile(r'Avg Time ([\d.]+)ms, Avg FPS = ([\d.]+)')
CTL = '@@ctl '  # python-worker control-line prefix; other stdout lines are runtime logs


# ---------------------------------------------------------------- analysis
# Pure functions of event rows; stdlib only. Window semantics:
#   start: vendor = arrival of 'Begin perf ...'; python = first submit
#   end:   last host-observed completion
# The all-active window [max(start), min(end)] is where every process of the
# arm was inside its measured loop; it is the headline throughput window.

def process_window(rows, t_begin_ns=None):
    completions = sorted(r['t_complete_ns'] for r in rows)
    starts = [r['t_submit_ns'] for r in rows if r.get('t_submit_ns') is not None]
    start = t_begin_ns if t_begin_ns is not None else min(starts)
    return {'start_ns': start, 'end_ns': completions[-1], 'completions': completions}


def percentile(values, q):
    """Linear-interpolated percentile (NumPy's default method)."""
    s = sorted(values)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def latency_summary(values):
    return {'p50': percentile(values, 50), 'p95': percentile(values, 95),
            'mean': statistics.fmean(values), 'count': len(values)}


def execution_metrics(rows, begins):
    """Metrics for one arm execution. rows: that execution's event rows;
    begins: {proc_id: t_begin_ns or None}."""
    procs = sorted({r['proc_id'] for r in rows})
    if set(procs) != set(begins):
        raise ValueError(f'event processes {procs} != recorded processes {sorted(begins)}')
    valid = [r for r in rows if r.get('correct', True)]
    win = {p: process_window([r for r in valid if r['proc_id'] == p], begins[p]) for p in procs}
    u0 = min(w['start_ns'] for w in win.values())
    u1 = max(w['end_ns'] for w in win.values())
    a0 = max(w['start_ns'] for w in win.values())
    a1 = min(w['end_ns'] for w in win.values())
    per_proc = {}
    for p in procs:
        w = win[p]
        prow = [r for r in rows if r['proc_id'] == p]
        dur = (w['end_ns'] - w['start_ns']) / 1e9
        m = {'requests': len(prow), 'validated': len(w['completions']),
             'window_s': dur, 'throughput_rps': len(w['completions']) / dur if dur > 0 else None}
        if prow[0].get('latency_us') is not None:
            m['host_latency_us'] = latency_summary([r['latency_us'] for r in prow])
        if prow[0].get('vendor_elapsed_ms') is not None:
            m['vendor_self_reported_rknn_run_ms'] = latency_summary(
                [r['vendor_elapsed_ms'] for r in prow])
        per_proc[p] = m
    all_active_ns = a1 - a0
    # completions strictly after a0 and up to a1, summed over processes
    in_active = sum(1 for w in win.values() for t in w['completions'] if a0 < t <= a1)
    rates = [m['throughput_rps'] for m in per_proc.values() if m['throughput_rps']]
    return {
        'processes': len(procs),
        'all_correct': len(valid) == len(rows),
        'validated': len(valid), 'total': len(rows),
        'union_window_s': (u1 - u0) / 1e9,
        'union_throughput_rps': len(valid) / ((u1 - u0) / 1e9) if u1 > u0 else None,
        'all_active_window_s': max(all_active_ns, 0) / 1e9,
        'all_active_fraction_of_union': max(all_active_ns, 0) / (u1 - u0) if u1 > u0 else None,
        'all_active_throughput_rps': in_active / (all_active_ns / 1e9) if all_active_ns > 0 else None,
        'fairness': min(rates) / max(rates) if len(rates) > 1 else None,
        'per_process': per_proc,
    }


def _ratio(a, b):
    return a / b if (a is not None and b) else None


def _ranges_overlap(x, y):
    return bool(x and y) and min(x) <= max(y) and min(y) <= max(x)


def analyze(events, executions, config):
    """analysis.json content; pure function of events.jsonl + run.json."""
    per_arm = {}
    for arm in config['arms']:
        reps = []
        for ex in sorted((e for e in executions if e['arm'] == arm), key=lambda e: e['repeat']):
            rows = [r for r in events if r['arm'] == arm and r['repeat'] == ex['repeat']]
            m = execution_metrics(rows, {p['proc_id']: p.get('t_begin_ns') for p in ex['processes']})
            m['repeat'] = ex['repeat']
            reps.append(m)
        head = [m['all_active_throughput_rps'] for m in reps if m['all_active_throughput_rps']]
        union = [m['union_throughput_rps'] for m in reps if m['union_throughput_rps']]
        entry = {
            'repeats': reps,
            'median_all_active_throughput_rps': statistics.median(head) if head else None,
            'all_active_throughput_range_rps': [min(head), max(head)] if head else None,
            'median_union_throughput_rps': statistics.median(union) if union else None,
            'all_correct': all(m['all_correct'] for m in reps),
        }
        vend = [pm['vendor_self_reported_rknn_run_ms']['mean'] for m in reps
                for pm in m['per_process'].values() if 'vendor_self_reported_rknn_run_ms' in pm]
        if vend:
            entry['vendor_self_reported_mean_rknn_run_ms_median'] = statistics.median(vend)
        host = [pm['host_latency_us']['p50'] for m in reps
                for pm in m['per_process'].values() if 'host_latency_us' in pm]
        if host:
            entry['host_latency_p50_us_median'] = statistics.median(host)
        per_arm[arm] = entry

    def med(arm):
        return per_arm.get(arm, {}).get('median_all_active_throughput_rps')

    def rng(arm):
        return per_arm.get(arm, {}).get('all_active_throughput_range_rps')

    sep_r, ctl_r = rng(SEPARATE), rng(CONTROL)
    comparisons = {
        'scaling_2proc_separate_cores_vs_1proc': _ratio(med(SEPARATE), med(BASELINE)),
        'scaling_2proc_same_core_control_vs_1proc': _ratio(med(CONTROL), med(BASELINE)),
        'separate_cores_vs_same_core_control': _ratio(med(SEPARATE), med(CONTROL)),
        'separate_vs_control_per_repeat_ranges_overlap':
            _ranges_overlap(sep_r, ctl_r) if (sep_r and ctl_r) else None,
        'separate_min_vs_control_max': _ratio(sep_r[0], ctl_r[1]) if (sep_r and ctl_r) else None,
    }
    return {
        'engine': config['engine'],
        'per_arm': per_arm,
        'comparisons': comparisons,
        'headline_metric': 'all_active_throughput_rps: completions in the window where '
                           'every process of the arm was inside its measured loop',
        'interpretation': [
            'All throughput windows are host-observed (CLOCK_MONOTONIC); none are '
            'device-side evidence.',
            'Separate-cores throughput clearly exceeding the same-core control '
            '(non-overlapping per-repeat ranges) suggests, but does not prove, '
            'device-side concurrency; failing to exceed it with no shared interpreter '
            'places the serialization below Python (runtime/driver/device).',
            'Core masks are REQUESTED values; the runtime substitutes silently and '
            'exposes no accepted-mask query (G0).',
            'vendor_self_reported_* values are the vendor binary\'s own rknn_run() '
            'timings (gettimeofday, 10 us print resolution): a separate namespace, '
            'never subtracted from or merged with host timestamps.',
        ],
        'evidence_strength': 'host-observed only; no device counters or traces',
    }


# ---------------------------------------------------------------- vendor engine

def parse_vendor_output(lines):
    """Split timestamped vendor stdout lines [(t_ns, text)] into the measured
    phase. Warm-up lines (before 'Begin perf ...') are excluded."""
    t_begin, measured, avg = None, [], None
    for t, text in lines:
        if t_begin is None:
            if text.strip() == 'Begin perf ...':
                t_begin = t
            continue
        m = VENDOR_LINE.match(text)
        if m:
            measured.append({'seq': int(m.group(1)), 't_complete_ns': t,
                             'vendor_elapsed_ms': float(m.group(2))})
            continue
        m = VENDOR_AVG.search(text)
        if m:
            avg = {'avg_ms': float(m.group(1)), 'avg_fps': float(m.group(2))}
    return t_begin, measured, avg


def cpus_allowed_list(pid):
    """A running process's Cpus_allowed_list (kernel cpu-list text), or None."""
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('Cpus_allowed_list:'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return None


def mapped_runtime_path(pid):
    """Path of the librknnrt actually mapped by a running process (hashed
    later, off the line-timestamping thread)."""
    try:
        for line in Path(f'/proc/{pid}/maps').read_text().splitlines():
            if 'librknnrt' in line:
                return line.split()[-1]
    except OSError:
        pass
    return None


def file_identity(path):
    import hashlib
    return {'path': path, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()} if path else None


def _reader(proc, sink, on_line=None):
    for text in proc.stdout:
        t = time.perf_counter_ns()
        sink.append((t, text.rstrip('\n')))
        if on_line:
            on_line(text)


def run_vendor_execution(binary, model, masks, loops, workdir, lib_dir, timeout, cpus=None):
    """Launch one rknn_benchmark process per requested mask simultaneously;
    returns (process records, event rows). Aborts loudly on any failure.
    cpus (optional): CPU affinity applied in the child before exec; each
    record carries the process's Cpus_allowed_list read during its loop."""
    env = dict(os.environ)
    if lib_dir:
        # Debian ships a second librknnrt in /lib/aarch64-linux-gnu that the
        # loader prefers by default; pin the directory RKNNLite loads from.
        env['LD_LIBRARY_PATH'] = lib_dir
    procs = []
    for i, m in enumerate(masks):
        d = Path(workdir) / f'proc{i}'
        d.mkdir(parents=True, exist_ok=True)  # binary writes rt_output*.npy into cwd
        cmd = ['stdbuf', '-oL', str(Path(binary).resolve()), str(Path(model).resolve()),
               '', str(loops), str(VENDOR_MASK[m])]
        procs.append({'proc_id': f'proc{i}_core{m}', 'mask': m, 'cmd': cmd, 'cwd': d, 'lines': []})
    for p in procs:  # spawn back-to-back: the shell-barrier equivalent for a binary we cannot pause
        p['t_spawn_ns'] = time.perf_counter_ns()
        p['popen'] = subprocess.Popen(p['cmd'], cwd=p['cwd'], env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1,
                                      preexec_fn=(lambda: os.sched_setaffinity(0, cpus)) if cpus else None)
    for p in procs:
        pid = p['popen'].pid

        def grab(text, p=p, pid=pid):
            if text.strip() == 'Begin perf ...':
                p['runtime_path'] = mapped_runtime_path(pid)
                p['cpus_allowed'] = cpus_allowed_list(pid)
        p['thread'] = threading.Thread(target=_reader, args=(p['popen'], p['lines'], grab))
        p['thread'].start()
    records, rows, errors = [], [], []
    for p in procs:
        try:
            rc = p['popen'].wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p['popen'].kill()
            rc = 'timeout'
        p['thread'].join()
        p['popen'].stdout.close()
        (Path(p['cwd']) / 'stdout.log').write_text(''.join(f'{t} {s}\n' for t, s in p['lines']))
        t_begin, measured, avg = parse_vendor_output(p['lines'])
        if rc != 0 or t_begin is None or len(measured) != loops or avg is None:
            errors.append(f"{p['proc_id']}: rc={rc} begin={t_begin is not None} "
                          f"measured={len(measured)}/{loops} avg={avg is not None}")
        records.append({'proc_id': p['proc_id'], 'core_mask_requested': p['mask'],
                        'vendor_core_mask_arg': VENDOR_MASK[p['mask']], 'pid': p['popen'].pid,
                        'returncode': rc, 't_spawn_ns': p['t_spawn_ns'], 't_begin_ns': t_begin,
                        'runtime_library': file_identity(p.get('runtime_path')),
                        'cpus_requested': sorted(cpus) if cpus else None,
                        'cpus_allowed_list': p.get('cpus_allowed'),
                        'vendor_self_reported': avg, 'cmd': p['cmd'][2:]})
        rows += [{'proc_id': p['proc_id'], **r} for r in measured]
    if errors:
        raise SystemExit(f'FAIL: vendor execution errors {errors} — see {workdir}/*/stdout.log')
    return records, rows


# ---------------------------------------------------------------- python engine

class StdinBarrier:
    """Barrier across processes: report READY on stdout, block until GO on
    stdin. Matches threading.Barrier.wait's signature for worker() reuse;
    the orchestrator enforces the timeout."""
    def wait(self, timeout=None):
        print(f'{CTL}READY', flush=True)
        if sys.stdin.readline().strip() != 'GO':
            raise RuntimeError('barrier: expected GO from orchestrator')


def worker_main(a):
    """One context in its own interpreter: load + warm up, barrier, then the
    measured loop of multicontext_experiment.worker. Writes its request rows
    as a requests.jsonl shard and its identity (pid, clock, runtime, verified
    CPU affinity, negotiated capabilities, error) to worker.json, both in
    --shard-dir. --backend selects RKNN (default) or ORT contexts (#15)."""
    import benchmark
    import numpy as np
    from multicontext_experiment import attach_backend_times, make_backend, run_one, worker
    clock = time.get_clock_info('perf_counter')
    shard = Path(a.shard_dir)
    backend = make_backend(a, a.core_mask, shard / 'ort_profile' if a.backend_timestamps else None)
    placement = benchmark.Placement() if a.record_placement else None
    x = np.load(a.input, allow_pickle=False).astype(np.float32)
    ref = np.asarray(np.load(a.reference, allow_pickle=False), dtype=np.float32).reshape(-1)
    profile_file = None
    try:
        for _ in range(a.warmup):
            run_one(backend, x, a.nonblocking)              # warm-up uses the measured submission path
        out = {}
        worker(a.ctx_id, backend, x, ref, a.requests, a.atol, a.rtol, StdinBarrier(), out, placement,
               a.nonblocking)
        if a.backend_timestamps and not out[a.ctx_id]['error']:
            profile_file, events = backend.profile_events()
            attach_backend_times(out[a.ctx_id]['rows'], events, a.warmup)
    finally:
        backend.close()
    (shard / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out[a.ctx_id]['rows']))
    (shard / 'worker.json').write_text(json.dumps({
        'pid': os.getpid(), 'clock': clock.implementation, 'cpus_allowed': benchmark.cpus_allowed(),
        'runtime': backend.runtime, 'runtime_library': getattr(backend, 'runtime_library', None),
        'runtime_version': backend.runtime_version,
        'capabilities': backend.capabilities(a.core_mask, a.backend_timestamps), 'profile_file': profile_file,
        'error': out[a.ctx_id]['error']}) + '\n')
    print(f'{CTL}DONE', flush=True)


def run_python_execution(a, masks, workdir, timeout, ctx_prefix='proc', id_key='proc_id'):
    """One Python process per requested mask (own interpreter + RKNNLite),
    released together by a stdin barrier once every worker is warm. Each
    worker writes a requests.jsonl shard; the shards are merged here, the
    context id under id_key ('proc_id' for this experiment, 'context_id'
    for multicontext_experiment --processes). Returns (process records, rows)."""
    procs = []
    for i, m in enumerate(masks):
        d = Path(workdir) / f'proc{i}'
        d.mkdir(parents=True, exist_ok=True)
        pid_ = f'{ctx_prefix}{i}_core{m}'
        cmd = [sys.executable, str(SCRIPTS / 'process_parallel_experiment.py'), '--worker',
               '--model', a.model, '--input', a.input, '--reference', a.reference,
               '--core-mask', m, '--ctx-id', pid_, '--requests', str(a.requests),
               '--warmup', str(a.warmup), '--atol', str(a.atol), '--rtol', str(a.rtol),
               '--shard-dir', str(d), '--backend', getattr(a, 'backend', 'rknn')]
        if getattr(a, 'backend_timestamps', False):
            cmd.append('--backend-timestamps')
        if getattr(a, 'record_placement', False):
            cmd.append('--record-placement')
        if getattr(a, 'nonblocking', False):
            cmd.append('--nonblocking')
        ready = threading.Event()
        p = {'proc_id': pid_, 'mask': m, 'dir': d, 'lines': [], 'ready': ready}
        p['popen'] = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1)
        # 'in', not startswith: runtime C logs share the fd and may leave a
        # partial line in front of the control message
        p['thread'] = threading.Thread(target=_reader, args=(
            p['popen'], p['lines'],
            lambda text, ev=ready: ev.set() if f'{CTL}READY' in text else None))
        p['thread'].start()
        procs.append(p)
    deadline = time.monotonic() + timeout
    while not all(p['ready'].is_set() for p in procs):
        dead = [p['proc_id'] for p in procs if p['popen'].poll() is not None]
        if dead or time.monotonic() > deadline:
            for q in procs:
                q['popen'].kill()
            raise SystemExit(f'FAIL: {dead or "timeout"}: worker(s) never reached the barrier '
                             f'— see {workdir}')
        time.sleep(0.05)
    t_go = time.perf_counter_ns()
    for p in procs:  # release: one short write per worker, back-to-back
        p['popen'].stdin.write('GO\n')
        p['popen'].stdin.flush()
    records, rows, errors = [], [], []
    for p in procs:
        try:
            rc = p['popen'].wait(timeout=max(deadline - time.monotonic(), 1))
        except subprocess.TimeoutExpired:
            p['popen'].kill()
            rc = 'timeout'
        p['thread'].join()
        p['popen'].stdout.close()
        p['popen'].stdin.close()
        (p['dir'] / 'stdout.log').write_text(''.join(f'{t} {s}\n' for t, s in p['lines']))
        meta_file, shard_file = p['dir'] / 'worker.json', p['dir'] / 'requests.jsonl'
        res = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        shard = ([json.loads(line) for line in shard_file.read_text().splitlines() if line.strip()]
                 if shard_file.exists() else [])
        if rc != 0 or res.get('error') or len(shard) != a.requests:
            errors.append(f"{p['proc_id']}: rc={rc} error={res.get('error')} rows={len(shard)}")
        elif res.get('clock') != 'clock_gettime(CLOCK_MONOTONIC)':
            errors.append(f"{p['proc_id']}: perf_counter is {res.get('clock')}, not a shared clock")
        records.append({'proc_id': p['proc_id'], 'core_mask_requested': p['mask'],
                        'pid': res.get('pid'), 'returncode': rc, 't_go_ns': t_go,
                        't_begin_ns': None, 'clock': res.get('clock'),
                        'cpus_allowed': res.get('cpus_allowed'), 'runtime': res.get('runtime'),
                        'capabilities': res.get('capabilities'), 'profile_file': res.get('profile_file'),
                        'runtime_library': res.get('runtime_library'),
                        'runtime_version': res.get('runtime_version')})
        for r in shard:
            r = dict(r)
            r[id_key] = r.pop('context_id')
            rows.append(r)
    if errors:
        raise SystemExit(f'FAIL: python execution errors {errors} — see {workdir}')
    return records, rows


# ---------------------------------------------------------------- driver

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--engine', choices=('vendor', 'python'), default='vendor')
    p.add_argument('--model', default='artifacts/small_cnn_rk3576.rknn')
    p.add_argument('--input', default='artifacts/input.npy')
    p.add_argument('--reference', default='artifacts/reference.npy')
    p.add_argument('--binary', default='artifacts/rknn_benchmark')
    p.add_argument('--binary-provenance', default='artifacts/rknn_benchmark.provenance.json')
    p.add_argument('--runtime-lib-dir', default='/usr/lib',
                   help='LD_LIBRARY_PATH for the vendor binary (empty string: loader default)')
    p.add_argument('--loops', type=int, default=200, help='vendor: measured loops per process')
    p.add_argument('--requests', type=int, default=200, help='python: measured requests per process')
    p.add_argument('--warmup', type=int, default=30, help='python: warm-up calls per process')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed', type=int, default=20261022)
    p.add_argument('--timeout', type=float, default=600)
    p.add_argument('--atol', type=float, help='python engine (default: benchmark.py RKNN default)')
    p.add_argument('--rtol', type=float, help='python engine (default: benchmark.py RKNN default)')
    p.add_argument('--out', default='results_process_parallel')
    p.add_argument('--reanalyze', action='store_true')
    # internal: python-engine worker
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--core-mask', help=argparse.SUPPRESS)
    p.add_argument('--ctx-id', help=argparse.SUPPRESS)
    p.add_argument('--shard-dir', help=argparse.SUPPRESS)
    p.add_argument('--backend', default='rknn', help=argparse.SUPPRESS)
    p.add_argument('--backend-timestamps', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--record-placement', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--nonblocking', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.record_placement and not a.worker:
        # worker-internal (multicontext_experiment --processes): this orchestrator's own run.json
        # does not declare placement in config/coverage, so recording it here would contradict G5
        p.error('--record-placement is worker-internal; use multicontext_experiment.py --record-placement')
    if a.nonblocking and not a.worker:
        # worker-internal (multicontext_experiment --processes --nonblocking, #48), for the same reason
        p.error('--nonblocking is worker-internal; use multicontext_experiment.py --nonblocking')
    if a.worker or not a.reanalyze:     # every path that builds a context (--reanalyze stays stdlib-only)
        from multicontext_experiment import backend_args_error
        if backend_args_error(a):
            p.error(backend_args_error(a))
        import benchmark  # provenance helpers + tolerance defaults (imports NumPy)
        a.atol = benchmark.RKNN_DEFAULT_ATOL if a.atol is None else a.atol
        a.rtol = benchmark.RKNN_DEFAULT_RTOL if a.rtol is None else a.rtol
    if a.worker:
        return worker_main(a)
    out = Path(a.out)

    if a.reanalyze:
        events = [json.loads(l) for l in (out / 'events.jsonl').read_text().splitlines() if l.strip()]
        run = json.loads((out / 'run.json').read_text())
        analysis = analyze(events, run['executions'], run['configuration'])
        (out / 'analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
        print(json.dumps(analysis['comparisons'], indent=2))
        return

    binary = None
    if a.engine == 'vendor':
        # the experiment's premise is the UNMODIFIED vendor binary: an
        # unverifiable binary aborts, like every other provenance failure
        bp = Path(a.binary_provenance)
        if not bp.exists():
            raise SystemExit(f'FAIL: no build provenance at {bp}; build with make rknn-benchmark')
        binary = {'path': a.binary, 'sha256': benchmark.sha(a.binary),
                  'build_provenance': json.loads(bp.read_text())}
        if binary['build_provenance']['binary_sha256'] != binary['sha256']:
            raise SystemExit('FAIL: binary does not match its build provenance')
    out.mkdir(parents=True, exist_ok=True)
    config = {'engine': a.engine, 'arms': list(ARMS), 'arm_masks': ARMS,
              'repeats': a.repeats, 'seed': a.seed}
    if a.engine == 'vendor':
        config.update({'loops_per_process': a.loops, 'vendor_warmup_per_process': 5,
                       'runtime_lib_dir': a.runtime_lib_dir or None,
                       'vendor_input': 'none (binary default: zero-filled uint8 NHWC, set once)'})
    else:
        config.update({'requests_per_process': a.requests, 'warmup_per_process': a.warmup,
                       'atol': a.atol, 'rtol': a.rtol})
    rng = random.Random(a.seed)
    executions, events, order_log = [], [], []
    load_pre = benchmark.loadavg()
    for repeat in range(a.repeats):
        order = list(ARMS)
        rng.shuffle(order)
        order_log.append(order)
        for arm in order:
            workdir = out / 'logs' / f'r{repeat}_{arm}'
            if a.engine == 'vendor':
                recs, rows = run_vendor_execution(a.binary, a.model, ARMS[arm], a.loops, workdir,
                                                  a.runtime_lib_dir, a.timeout)
            else:
                recs, rows = run_python_execution(a, ARMS[arm], workdir, a.timeout)
            executions.append({'arm': arm, 'repeat': repeat, 'processes': recs})
            events += [{'arm': arm, 'repeat': repeat, **r} for r in rows]
            print(f'repeat {repeat} {arm}: done', flush=True)
    load_post = benchmark.loadavg()
    libs = {json.dumps(pr['runtime_library'], sort_keys=True)
            for ex in executions for pr in ex['processes']}
    if len(libs) != 1 or 'null' in libs:
        raise SystemExit(f'FAIL: loaded runtime not uniform/recorded across processes: {libs}')

    run = {'schema_version': 'process-parallel-0.1',
           'utc': datetime.now(timezone.utc).isoformat(),
           'run_id': uuid.uuid4().hex,
           **benchmark.git_provenance(),
           'host': benchmark.host_provenance(),
           'resolved_packages': benchmark.resolved_packages(),
           'loadavg_pre': load_pre, 'loadavg_post': load_post,
           'model_file': a.model, 'model_sha256': benchmark.sha(a.model),
           'loaded_runtime_library': json.loads(libs.pop()),
           'clock': 'time.perf_counter_ns',
           'clock_info': str(time.get_clock_info('perf_counter')),
           'arm_order_per_repeat': order_log,
           'configuration': config,
           'executions': executions,
           'coverage': {
               'throughput_windows': 'host CLOCK_MONOTONIC, one namespace across processes',
               'device_core_execution': 'NOT observed',
               'accepted_core_mask': 'NOT exposed by runtime (G0)',
               'cpu_placement_and_frequency': 'NOT measured (no affinity set)'}}
    if a.engine == 'vendor':
        run['binary'] = binary
        run['coverage'].update({
            'vendor_self_reported': "rknn_run() only, gettimeofday, binary's own namespace",
            'output_correctness': 'NOT checked (zero input; binary has no reference)',
            'event_t_complete_ns': 'host arrival time of the line-buffered stdout line'})
    else:
        run.update({'input_sha256': benchmark.sha(a.input),
                    'reference_sha256': benchmark.sha(a.reference)})
        run['coverage']['request_latency'] = 'host wall time, submit..complete per request'
    (out / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    (out / 'events.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in events))
    analysis = analyze(events, executions, config)
    (out / 'analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
    print(json.dumps(analysis['comparisons'], indent=2))
    if not all(r.get('correct', True) for r in events):
        raise SystemExit('FAIL: some requests failed validation; see events.jsonl')


if __name__ == '__main__':
    main()
