#!/usr/bin/env python3
"""Issue #20: STREAM co-run, memory contention between the CPU and the NPU
(docs/preregistration-stream-corun.md). --mode arm is board-only; --mode
analyze is stdlib-only and runs anywhere.

Workloads, each in its own clock namespace:
- STREAM (unmodified stream.c 5.10, scripts/build_stream.sh): 4 OpenMP
  threads, one per A72 core (CPUs 4-7). Its rates are STREAM-reported: its
  own gettimeofday timing of its kernels, i.e. CPU-side bandwidth only.
- benchmark.py ResNet50 (RKNNLite), submitter pinned to the A53 cluster
  (CPUs 0-3), where #24 found its call time unimodal. inference_us is
  synchronous call wall time, never NPU execution time.
- vendor rknn_benchmark (unmodified v2.3.2) on CPUs 0-3: rknn_run() only,
  self-reported in its own namespace (process_parallel_experiment.py).

Arms:  S   STREAM alone (3 invocations)
       N   benchmark.py alone (30 warm-up + 200 x 3)
       V   vendor alone (3 invocations x 200 loops)
       CS  STREAM measured (3 invocations) while benchmark.py runs throughout
       CN  benchmark.py measured while STREAM runs back to back throughout
       CV  vendor measured while STREAM runs back to back throughout
Every arm is bracketed by residency.py snapshots (cpufreq, devfreq incl. the
DDR controller, NPU runtime PM) and thermal-zone readings: OS counters and
sensors, not power. Process lifetimes are perf_counter_ns (CLOCK_MONOTONIC);
they only place workloads in time, they never enter a measured quantity.

  --mode arm --arm A --out DIR [--smoke]     one arm (board)
  --mode analyze --runs DIR --out FILE       schedule.txt + p<pass>_<arm>/arm.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ARMS = ('S', 'N', 'V', 'CS', 'CN', 'CV')
STREAM_CPUS = [4, 5, 6, 7]
NPU_CPUS = [0, 1, 2, 3]
STREAM_ENV = {'OMP_NUM_THREADS': '4', 'OMP_PROC_BIND': 'close', 'OMP_PLACES': 'cores'}
STREAM_ARRAY_SIZE = 20000000            # registered build (artifacts/stream.provenance.json)
PROBE_DELAY_S = 1.5                     # STREAM's threads exist from its first parallel region (array init)
CN_LEAD_S = 3.0                         # background STREAM start -> measured NPU start
CS_LEAD_S = 8.0                         # background benchmark start -> first measured STREAM (> load + warm-up)
REGISTERED = {'stream_n': 3, 'vendor_n': 3, 'vendor_loops': 200, 'bench_args': [],
              'cs_bg_args': ['--iterations', '2800', '--repeats', '1']}
SMOKE = {'stream_n': 1, 'vendor_n': 1, 'vendor_loops': 50,
         'bench_args': ['--warmup', '5', '--iterations', '20', '--repeats', '1'],
         'cs_bg_args': ['--iterations', '900', '--repeats', '1']}
DDR_MAX_HZ, NPU_MAX_HZ, A72_MAX_KHZ = 2736000000, 950000000, '2208000'
# predictions and checks (docs/preregistration-stream-corun.md)
STREAM_RATIO_MAX = 0.98                 # P1: median(CS) / median(S) Triad avg-time rate
NPU_RATIO_MIN = 1.02                    # P2, P3: median(co-run) / median(alone)
COVERAGE_MIN = 0.98                     # M1: foreground covered by background lifetimes
DVFS_SHARE_MIN = 0.95                   # M2: calls at the DDR and NPU maximum
A72_MAX_SHARE_MIN = 0.95                # M3: A72 policy at its maximum during STREAM arms
KERNELS = ('Copy', 'Scale', 'Add', 'Triad')
KERNEL_LINE = re.compile(r'^(Copy|Scale|Add|Triad):\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$')


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def median(values):
    s = sorted(values)
    if not s:
        return None
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


# --- STREAM output (pure) ---------------------------------------------------------

def stream_bytes(n):
    """Bytes STREAM counts per kernel pass over arrays of n doubles."""
    return {'Copy': 16 * n, 'Scale': 16 * n, 'Add': 24 * n, 'Triad': 24 * n}


def parse_stream(text):
    """STREAM 5.10 stdout -> version, configuration, per-kernel best rate (MB/s
    = 1e6 B/s, from the minimum time) and avg/min/max time, plus the rate from
    the average time, which carries contention the best time can miss."""
    out = {'version': None, 'array_size': None, 'ntimes': None, 'threads_counted': None,
           'validates': 'Solution Validates' in text, 'kernels': {}}
    for line in text.splitlines():
        line = line.strip()
        m = KERNEL_LINE.match(line)
        if m:
            best, avg, lo, hi = map(float, m.groups()[1:])
            out['kernels'][m.group(1)] = {'best_rate_mbs': best, 'avg_time_s': avg, 'min_time_s': lo,
                                          'max_time_s': hi}
        elif line.startswith('STREAM version'):
            v = re.search(r'Revision: ([\d.]+)', line)
            out['version'] = v.group(1) if v else None
        elif line.startswith('Array size ='):
            out['array_size'] = int(line.split('=')[1].split('(')[0])
        elif line.startswith('Each kernel will be executed'):
            out['ntimes'] = int(line.split('executed')[1].split('times')[0])
        elif line.startswith('Number of Threads counted'):
            out['threads_counted'] = int(line.split('=')[1])
    if out['array_size']:
        nbytes = stream_bytes(out['array_size'])
        for k, v in out['kernels'].items():
            v['avg_rate_mbs'] = nbytes[k] / v['avg_time_s'] / 1e6 if v['avg_time_s'] else None
    return out


# --- processes (board) ------------------------------------------------------------

def thread_placement(pid):
    """{tid: Cpus_allowed_list text, current CPU} for every thread of pid, read
    from procfs once while it runs (OpenMP binds each STREAM thread to a core)."""
    from benchmark import stat_processor
    out = {}
    for t in sorted(Path(f'/proc/{pid}/task').glob('*'), key=lambda p: int(p.name)):
        try:
            status, stat = (t / 'status').read_text(), (t / 'stat').read_text()
        except OSError:
            continue                    # the thread exited between listing and reading
        allowed = next((line.split(':', 1)[1].strip() for line in status.splitlines()
                        if line.startswith('Cpus_allowed_list:')), None)
        out[t.name] = {'cpus_allowed_list': allowed, 'cpu': stat_processor(stat)}
    return out


class Child:
    """A subprocess with its CPU affinity applied before exec, stdout+stderr
    to a log file, and its lifetime on CLOCK_MONOTONIC."""

    def __init__(self, cmd, cpus, log, env=None):
        self.cmd, self.log = [str(c) for c in cmd], Path(log)
        self.fh = open(self.log, 'w')
        self.t_start_ns = time.perf_counter_ns()
        self.popen = subprocess.Popen(self.cmd, stdout=self.fh, stderr=subprocess.STDOUT,
                                      env={**os.environ, **(env or {})},
                                      preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        self.cpus, self.t_end_ns, self.returncode = list(cpus), None, None

    def wait(self, timeout=None):
        self.returncode = self.popen.wait(timeout)
        self.t_end_ns = time.perf_counter_ns()
        self.fh.close()
        return self.returncode

    def record(self):
        return {'cmd': self.cmd, 'pid': self.popen.pid, 'cpus_requested': self.cpus, 'log': self.log.name,
                't_start_ns': self.t_start_ns, 't_end_ns': self.t_end_ns, 'returncode': self.returncode}


def stream_invocation(binary, log, cpus=STREAM_CPUS, probe_delay=PROBE_DELAY_S, timeout=900):
    c = Child([binary], cpus, log, STREAM_ENV)
    time.sleep(probe_delay)
    threads = thread_placement(c.popen.pid) if c.popen.poll() is None else {}
    c.wait(timeout)
    return {**c.record(), 'threads': threads, **parse_stream(c.log.read_text())}


class StreamLoop(threading.Thread):
    """Background load: STREAM invocations back to back until stop(); the one
    running at stop() is terminated (recorded, never parsed as a result)."""

    def __init__(self, binary, d, cpus=STREAM_CPUS, probe_delay=PROBE_DELAY_S):
        super().__init__(daemon=True)
        self.binary, self.d, self.cpus, self.probe_delay = binary, Path(d), cpus, probe_delay
        self.lock, self.stopping, self.current, self.invocations = threading.Lock(), threading.Event(), None, []

    def run(self):
        i = 0
        while True:
            with self.lock:
                if self.stopping.is_set():
                    return
                c = self.current = Child([self.binary], self.cpus, self.d / f'bg_stream_{i}.txt', STREAM_ENV)
            threads = {}
            if not self.stopping.wait(self.probe_delay) and c.popen.poll() is None:
                threads = thread_placement(c.popen.pid)
            rc = c.wait()
            rec = {**c.record(), 'threads': threads, 'terminated': rc != 0 and self.stopping.is_set()}
            if rc == 0:
                rec.update(parse_stream(c.log.read_text()))
            self.invocations.append(rec)
            i += 1

    def stop(self):
        with self.lock:
            self.stopping.set()
            if self.current is not None and self.current.popen.poll() is None:
                self.current.popen.terminate()
        self.join()


def bench_cmd(a, out, extra):
    return [sys.executable, SCRIPTS / 'benchmark.py', '--backend', 'rknn', '--model', a.model,
            '--input', a.input, '--reference', a.reference, '--atol', '0.06', '--rtol', '0',
            '--tolerance-basis', a.basis, '--core-mask', '0', '--cpus', '0-3', '--record-placement',
            '--out', out, *extra]


def bench_child(a, d, name, extra):
    return Child(bench_cmd(a, d / name, extra), NPU_CPUS, d / f'{name}.log')


def vendor_invocation(a, d, loops):
    from process_parallel_experiment import run_vendor_execution
    t0 = time.perf_counter_ns()
    records, rows = run_vendor_execution(a.vendor, a.model, ['0'], loops, d, '/usr/lib', 600, cpus=NPU_CPUS)
    return {'t_start_ns': t0, 't_end_ns': time.perf_counter_ns(), 'process': records[0],
            'rows': [{'seq': r['seq'], 't_complete_ns': r['t_complete_ns'],
                      'vendor_elapsed_ms': r['vendor_elapsed_ms']} for r in rows]}


def thermal():
    out = {}
    for z in sorted(Path('/sys/class/thermal').glob('thermal_zone*')):
        try:
            out[(z / 'type').read_text().strip()] = int((z / 'temp').read_text()) / 1000
        except (OSError, ValueError):
            pass
    return out


def binary_identity(path, provenance):
    import benchmark
    prov = json.loads(Path(provenance).read_text())
    sha = benchmark.sha(path)
    if prov.get('binary_sha256') != sha:
        raise SystemExit(f'FAIL: {path} SHA256 {sha} does not match its build provenance {provenance}')
    return {'path': path, 'sha256': sha, 'build_provenance': prov}


def run_arm(a):
    import benchmark
    from residency import delta, snapshot
    cfg = SMOKE if a.smoke else REGISTERED
    _, allowed = benchmark.pin(argparse.Namespace(cpus='0-3'))   # the driver stays off STREAM's cores
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    rec = {'arm': a.arm, 'smoke': a.smoke, 'configuration': cfg, 'utc_start': datetime.now(timezone.utc).isoformat(),
           'driver_cpus_allowed': allowed, 'stream_env': STREAM_ENV, 'stream_cpus': STREAM_CPUS,
           'npu_cpus': NPU_CPUS, 'cn_lead_s': CN_LEAD_S, 'cs_lead_s': CS_LEAD_S,
           'stream_binary': binary_identity(a.stream, a.stream_provenance)}
    if a.arm in ('V', 'CV'):
        rec['vendor_binary'] = binary_identity(a.vendor, a.vendor_provenance)
    rec['loadavg_pre'], rec['cpufreq_pre'], rec['thermal_pre'] = benchmark.loadavg(), benchmark.cpufreq_snapshot(), thermal()
    pre, fg = snapshot(), {}

    def foreground(work):
        """The arm's measured work, bracketed by its own residency snapshots
        (the arm-level pair also spans leads and background tails)."""
        fg['pre'] = snapshot()
        out = work()
        fg['post'] = snapshot()
        return out

    def finished(c):
        c.wait()
        return c.record()

    def streams():
        return [stream_invocation(a.stream, d / f'stream_{i}.txt') for i in range(cfg['stream_n'])]

    def vendors():
        return [vendor_invocation(a, d / f'vendor_{i}', cfg['vendor_loops']) for i in range(cfg['vendor_n'])]

    if a.arm == 'S':
        rec['stream'] = foreground(streams)
    elif a.arm == 'N':
        rec['bench'] = foreground(lambda: finished(bench_child(a, d, 'bench', cfg['bench_args'])))
    elif a.arm == 'V':
        rec['vendor'] = foreground(vendors)
    elif a.arm == 'CS':
        bg = bench_child(a, d, 'bench_bg', cfg['cs_bg_args'])
        time.sleep(CS_LEAD_S)
        rec['stream'] = foreground(streams)
        rec['background_bench'] = finished(bg)
    else:                                                       # CN, CV: STREAM in the background
        loop = StreamLoop(a.stream, d)
        loop.start()
        time.sleep(CN_LEAD_S)
        try:
            if a.arm == 'CN':
                rec['bench'] = foreground(lambda: finished(bench_child(a, d, 'bench', cfg['bench_args'])))
            else:
                rec['vendor'] = foreground(vendors)
        finally:
            loop.stop()
        rec['background_stream'] = loop.invocations
    post = snapshot()
    rec.update({'thermal_post': thermal(), 'cpufreq_post': benchmark.cpufreq_snapshot(),
                'loadavg_post': benchmark.loadavg(), 'utc_end': datetime.now(timezone.utc).isoformat(),
                'residency_delta': delta(pre, post),
                'foreground_residency_delta': delta(fg['pre'], fg['post']), **benchmark.git_provenance(),
                'host': benchmark.host_provenance(), 'script_sha256': benchmark.sha(__file__),
                'model_sha256': benchmark.sha(a.model), 'input_sha256': benchmark.sha(a.input),
                'reference_sha256': benchmark.sha(a.reference),
                'coverage': {'memory_bandwidth': 'STREAM-reported CPU-side bandwidth + co-run interaction',
                             'npu_bandwidth_demand': 'NOT measured',
                             'npu_execution': 'NOT measured (inference_us is call wall time; vendor '
                                              'rknn_run is self-reported in its own namespace)',
                             'power': 'NOT measured',
                             'thermal': 'thermal-zone readings before/after each arm only; not controlled'}})
    (d / 'arm.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({'arm': a.arm, 'out': str(d)}))


# --- analysis (pure, stdlib) --------------------------------------------------------

def cpu_list(text):
    cpus = set()
    for part in (text or '').split(','):
        if part:
            lo, _, hi = part.partition('-')
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return sorted(cpus)


def threads_bound(threads):
    """STREAM's four threads, each bound to its own core within CPUs 4-7."""
    bound = [cpu_list(t['cpus_allowed_list']) for t in threads.values()]
    return (len(bound) == 4 and all(len(b) == 1 and b[0] in STREAM_CPUS for b in bound)
            and len({b[0] for b in bound}) == 4)


def stream_valid(inv):
    """A measured STREAM invocation counts only if it ran to completion as
    registered: validated, 4 threads counted, the registered array size, and
    its threads bound as registered."""
    return bool(inv.get('returncode') == 0 and inv.get('validates') and inv.get('threads_counted') == 4
                and inv.get('array_size') == STREAM_ARRAY_SIZE and threads_bound(inv.get('threads', {})))


def stream_rates(arm, kernel='Triad', key='avg_rate_mbs'):
    return [inv['kernels'][kernel][key] for inv in arm['stream'] if stream_valid(inv)]


def coverage(t0, t1, intervals):
    """Fraction of [t0, t1] covered by the union of intervals."""
    if t1 <= t0:
        return None
    covered, last = 0, t0
    for s, e in sorted(intervals):
        s, e = max(s, last), min(e, t1)
        if e > s:
            covered += e - s
            last = e
    return covered / (t1 - t0)


def foreground_interval(arm):
    if 'bench' in arm:
        return arm['bench']['t_start_ns'], arm['bench']['t_end_ns']
    return arm['vendor'][0]['t_start_ns'], arm['vendor'][-1]['t_end_ns']


def bench_run(d, name):
    s = json.loads((d / name / 'rknn_summary.json').read_text())
    rows = jsonl(d / name / 'rknn_samples.jsonl')
    return s, rows


def overlap_check(arm, d):
    """M1: the measured foreground ran entirely under its background load, and
    every process ran where registered."""
    out = {}
    if arm['arm'] in ('CN', 'CV'):
        t0, t1 = foreground_interval(arm)
        bg = arm['background_stream']
        out['coverage'] = coverage(t0, t1, [(b['t_start_ns'], b['t_end_ns']) for b in bg])
        probed = [b for b in bg if b['threads']]
        out['background_threads_bound'] = bool(probed) and all(threads_bound(b['threads']) for b in probed)
        out['ok'] = (out['coverage'] is not None and out['coverage'] >= COVERAGE_MIN
                     and out['background_threads_bound'])
    elif arm['arm'] == 'CS':
        bg, inv = arm['background_bench'], arm['stream']
        out['lead_s'] = (inv[0]['t_start_ns'] - bg['t_start_ns']) / 1e9
        out['background_outlasts_s'] = (bg['t_end_ns'] - inv[-1]['t_end_ns']) / 1e9
        out['background_returncode'] = bg['returncode']
        out['ok'] = out['lead_s'] >= CS_LEAD_S - 0.01 and out['background_outlasts_s'] > 0 and bg['returncode'] == 0
    else:
        out['ok'] = True
    if 'bench' in arm or 'background_bench' in arm:
        name = 'bench' if 'bench' in arm else 'bench_bg'
        s, _ = bench_run(d, name)
        out['npu_cpus_allowed'] = s['cpus_allowed']
        out['ok'] = out['ok'] and s['cpus_allowed'] == NPU_CPUS and s['all_correct'] and s['git_dirty'] is False
    for v in arm.get('vendor', []):
        out.setdefault('vendor_cpus_allowed', []).append(v['process']['cpus_allowed_list'])
        lib = (v['process'].get('runtime_library') or {}).get('path')
        out['ok'] = out['ok'] and cpu_list(v['process']['cpus_allowed_list']) == NPU_CPUS and lib == '/usr/lib/librknnrt.so'
    if 'stream' in arm:
        out['stream_valid'] = [stream_valid(inv) for inv in arm['stream']]
        out['ok'] = out['ok'] and all(out['stream_valid'])
    out['ok'] = out['ok'] and arm.get('git_dirty') is False
    return out


def dvfs_shares(rows):
    n = len(rows)
    return {'ddr_at_max': sum(r.get('ddr_hz_before') == DDR_MAX_HZ for r in rows) / n if n else None,
            'npu_at_max': sum(r.get('npu_hz_before') == NPU_MAX_HZ for r in rows) / n if n else None}


def a72_max_share(arm):
    """M3: the A72 policy's share of the measured foreground at its maximum."""
    khz = arm['foreground_residency_delta']['cpufreq'].get('policy4', {}).get('khz', {})
    return (khz.get(A72_MAX_KHZ) or {}).get('share')


def ratio(a, b):
    return a / b if (a is not None and b) else None


def summarize_arm(d, arm):
    """Per-arm quantities the predictions and the report use."""
    fg_dmc = arm['foreground_residency_delta']['devfreq'].get('dmc', {}).get('hz', {})
    out = {'arm': arm['arm'], 'overlap': overlap_check(arm, d), 'thermal_pre': arm['thermal_pre'],
           'thermal_post': arm['thermal_post'], 'a72_max_share': a72_max_share(arm),
           'dmc_hz_share': {k: v['share'] for k, v in arm['residency_delta']['devfreq'].get('dmc', {})
                            .get('hz', {}).items()},
           'dmc_hz_share_foreground': {k: v['share'] for k, v in fg_dmc.items()},
           'elapsed_s': arm['residency_delta']['elapsed_s'],
           'foreground_s': arm['foreground_residency_delta']['elapsed_s']}
    if 'stream' in arm:
        out['stream'] = {k: {'avg_rate_mbs': stream_rates(arm, k), 'best_rate_mbs': stream_rates(arm, k, 'best_rate_mbs')}
                         for k in KERNELS}
    if 'bench' in arm:
        s, rows = bench_run(d, 'bench')
        out['bench'] = {'run_medians_us': s['run_inference_median_us'], 'dvfs': dvfs_shares(rows),
                        'all_correct': s['all_correct']}
    if 'vendor' in arm:
        out['vendor'] = {'invocation_medians_ms': [median([r['vendor_elapsed_ms'] for r in v['rows']])
                                                   for v in arm['vendor']]}
    if 'background_bench' in arm:
        s, rows = bench_run(d, 'bench_bg')
        out['background_bench'] = {'median_us': s['run_inference_median_us'], 'dvfs': dvfs_shares(rows)}
    if 'background_stream' in arm:
        done = [b for b in arm['background_stream'] if b.get('kernels')]
        out['background_stream'] = {'invocations': len(arm['background_stream']), 'completed': len(done),
                                    'triad_avg_rate_mbs': [b['kernels']['Triad']['avg_rate_mbs'] for b in done]}
    return out


MISSING_EVIDENCE = (KeyError, TypeError, ZeroDivisionError, IndexError, ValueError)


def guarded(check, *args):
    try:
        ok, detail = check(*args)
    except MISSING_EVIDENCE as e:
        return {'pass': False, 'detail': f'evidence missing: {e!r}'}
    return {'pass': bool(ok), 'detail': detail}


def separated(alone, corun, direction, threshold):
    """Shared rule of P1-P3: three values per side, ranges disjoint in the
    predicted direction, and the ratio of medians past the threshold."""
    r = ratio(median(corun), median(alone))
    if direction == 'down':
        ok = len(alone) == 3 and len(corun) == 3 and max(corun) < min(alone) and r <= threshold
    else:
        ok = len(alone) == 3 and len(corun) == 3 and min(corun) > max(alone) and r >= threshold
    return ok, {'alone': alone, 'corun': corun, 'ratio_of_medians': r, 'threshold': threshold}


def evaluate(by):
    """by: {(pass, arm): summarize_arm(...)}. Each prediction per pass;
    PASS only if it holds in every pass (missing evidence fails)."""
    passes = sorted({p for p, _ in by})
    out = {}

    def per_pass(name, fn):
        res = {str(p): guarded(fn, p) for p in passes}
        out[name] = {'per_pass': res, 'result': 'PASS' if res and all(v['pass'] for v in res.values()) else 'FAIL'}

    per_pass('P1_stream_slowed_by_npu', lambda p: separated(
        by[(p, 'S')]['stream']['Triad']['avg_rate_mbs'], by[(p, 'CS')]['stream']['Triad']['avg_rate_mbs'],
        'down', STREAM_RATIO_MAX))
    per_pass('P2_rknnlite_call_slowed_by_stream', lambda p: separated(
        by[(p, 'N')]['bench']['run_medians_us'], by[(p, 'CN')]['bench']['run_medians_us'], 'up', NPU_RATIO_MIN))
    per_pass('P3_vendor_rknn_run_slowed_by_stream', lambda p: separated(
        by[(p, 'V')]['vendor']['invocation_medians_ms'], by[(p, 'CV')]['vendor']['invocation_medians_ms'],
        'up', NPU_RATIO_MIN))

    def m1(p):
        detail = {a: by[(p, a)]['overlap'] for a in ARMS}
        return all(v['ok'] for v in detail.values()), detail

    def m2(p):
        detail = {a: by[(p, a)]['bench']['dvfs'] for a in ('N', 'CN')}
        return all(v['ddr_at_max'] >= DVFS_SHARE_MIN and v['npu_at_max'] >= DVFS_SHARE_MIN
                   for v in detail.values()), detail

    def m3(p):
        detail = {a: by[(p, a)]['a72_max_share'] for a in ('S', 'CS')}
        return all(v >= A72_MAX_SHARE_MIN for v in detail.values()), detail

    per_pass('M1_overlap_and_placement', m1)
    per_pass('M2_npu_side_dvfs_at_max', m2)
    per_pass('M3_a72_at_max_during_stream', m3)
    return out


def describe(by):
    """Descriptive ratios per pass: every STREAM kernel (avg and best rate),
    the NPU-side ratios, and the background workloads' own figures."""
    out = {}
    for p in sorted({p for p, _ in by}):
        s, cs = by.get((p, 'S'), {}).get('stream'), by.get((p, 'CS'), {}).get('stream')
        rec = {}
        if s and cs:
            rec['stream_ratio_cs_over_s'] = {k: {m: ratio(median(cs[k][m]), median(s[k][m]))
                                                for m in ('avg_rate_mbs', 'best_rate_mbs')} for k in KERNELS}
        n, cn = by.get((p, 'N'), {}).get('bench'), by.get((p, 'CN'), {}).get('bench')
        if n and cn:
            rec['rknnlite_call_ratio_cn_over_n'] = ratio(median(cn['run_medians_us']), median(n['run_medians_us']))
        v, cv = by.get((p, 'V'), {}).get('vendor'), by.get((p, 'CV'), {}).get('vendor')
        if v and cv:
            rec['vendor_rknn_run_ratio_cv_over_v'] = ratio(median(cv['invocation_medians_ms']),
                                                           median(v['invocation_medians_ms']))
        out[str(p)] = rec
    return out


def analyze(a):
    root = Path(a.runs)
    by, errors = {}, {}
    for line in (root / 'schedule.txt').read_text().splitlines():
        ps, arm = line.split()
        d = root / f'p{ps}_{arm}'
        try:
            by[(int(ps), arm)] = summarize_arm(d, json.loads((d / 'arm.json').read_text()))
        except (OSError, ValueError, KeyError) as e:      # a failed arm is a finding: its predictions FAIL
            errors[f'p{ps}_{arm}'] = repr(e)
    report = {'arms': {f'p{p}_{arm}': v for (p, arm), v in sorted(by.items())}, 'errors': errors,
              'predictions': evaluate(by), 'descriptive': describe(by),
              'labels': {'stream': 'STREAM-reported CPU-side bandwidth (MB/s = 1e6 B/s), STREAM gettimeofday timing',
                         'bench': 'RKNNLite.inference call wall time (perf_counter_ns), not NPU execution time',
                         'vendor': "rknn_run() self-reported by the vendor binary, its own namespace",
                         'memory_bandwidth': 'STREAM-reported CPU-side bandwidth + co-run interaction; '
                                             'NPU bandwidth demand NOT measured'}}
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    for k, v in report['descriptive'].items():
        print(f'pass {k}: {json.dumps(v)}')
    print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))
    if errors:
        print(f'errors: {errors}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=('arm', 'analyze'), required=True)
    p.add_argument('--arm', choices=ARMS)
    p.add_argument('--out')
    p.add_argument('--runs')
    p.add_argument('--smoke', action='store_true', help='not data: shortened counts for a tooling check')
    p.add_argument('--stream', default='artifacts/stream')
    p.add_argument('--stream-provenance', default='artifacts/stream.provenance.json')
    p.add_argument('--vendor', default='artifacts/rknn_benchmark')
    p.add_argument('--vendor-provenance', default='artifacts/rknn_benchmark.provenance.json')
    p.add_argument('--model', default='artifacts/resnet50_rk3576.rknn')
    p.add_argument('--input', default='artifacts/resnet50_input.npy')
    p.add_argument('--reference', default='artifacts/resnet50_reference.npy')
    p.add_argument('--basis', default='artifacts/resnet50_tolerance_justification.json')
    a = p.parse_args()
    if a.mode == 'arm':
        if not (a.arm and a.out):
            p.error('--mode arm needs --arm and --out')
        run_arm(a)
    else:
        if not (a.runs and a.out):
            p.error('--mode analyze needs --runs and --out')
        analyze(a)


if __name__ == '__main__':
    main()
