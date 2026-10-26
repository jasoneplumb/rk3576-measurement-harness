#!/usr/bin/env python3
"""KWS Stage 6 sub-experiment W (issue #3, docs/preregistration-kws-stage6.md):
what an inference call costs after the NPU has been idle for a gap, and
whether the NPU was runtime-suspended when the call began.

Per trial (gaps in a seeded random order, each gap repeated): sleep for the
gap, read the NPU's runtime PM status and its active/suspended counters,
time one synchronous inference call with perf_counter_ns, read them again.
inference_us is the synchronous call's wall time, not accelerator execution
time; the runtime PM status is the kernel's view of the device, not a power
measurement. The input is fixed (seeded noise through the Stage 3 MFCC), so
only the gap varies.

  --out DIR   trials.jsonl + summary.json
"""
import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import RknnBackend, git_provenance, host_provenance, sha
from live_eval import cpufreq_khz, pin, warm_up
from mfcc import MfccFrontEnd
from stream_eval import WARMUP

GAPS_MS = (0, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
TRIALS_PER_GAP = 50
ORDER_SEED = 6


def npu_power_dir(root='/'):
    """The NPU device whose runtime PM is supported (the RK3576 also exposes
    an rknpu_dev platform device that reports 'unsupported')."""
    for d in sorted(Path(root, 'sys/devices/platform').glob('*npu*')):
        p = d / 'power'
        status = p / 'runtime_status'
        if status.exists() and status.read_text().strip() not in ('', 'unsupported'):
            return p
    return None


def pm_state(power):
    def num(name):
        try:
            return int((power / name).read_text())
        except (OSError, ValueError):
            return None
    return {'status': (power / 'runtime_status').read_text().strip(), 'active_ms': num('runtime_active_time'),
            'suspended_ms': num('runtime_suspended_time')}


def trial_order(gaps=GAPS_MS, per_gap=TRIALS_PER_GAP, seed=ORDER_SEED):
    order = [g for g in gaps for _ in range(per_gap)]
    random.Random(seed).shuffle(order)
    return order


def summarize(trials):
    out = {}
    for g in sorted({t['gap_ms'] for t in trials}):
        rows = [t for t in trials if t['gap_ms'] == g]
        us = np.array([t['inference_us'] for t in rows], np.float64)
        out[str(g)] = {'n': len(rows), 'inference_us': {
            'median': float(np.median(us)), 'p95': float(np.percentile(us, 95)), 'min': float(us.min()),
            'max': float(us.max())},
            'suspended_before': sum(t['before']['status'] == 'suspended' for t in rows),
            'suspended_after': sum(t['after']['status'] == 'suspended' for t in rows)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--core-mask', choices=list(RknnBackend.CORE_MASKS), default='0')
    p.add_argument('--cpus', help="this process's CPU affinity (kernel cpu-list), verified")
    p.add_argument('--out', required=True)
    a = p.parse_args()
    requested, allowed = pin(a)
    power = npu_power_dir()
    if power is None:
        raise SystemExit('FAIL: no NPU device with runtime PM support found')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    front = MfccFrontEnd()
    backend = RknnBackend(a.model, a.core_mask)
    order, trials = trial_order(), []
    start = datetime.now(timezone.utc).isoformat()
    try:
        x = warm_up(front, backend, WARMUP)
        with open(out / 'trials.jsonl', 'w') as f:
            for i, gap in enumerate(order):
                time.sleep(gap / 1000)
                before = pm_state(power)
                freq = cpufreq_khz()
                t0 = time.perf_counter_ns()
                y = backend.infer(x)
                t1 = time.perf_counter_ns()
                after = pm_state(power)
                t = {'trial': i, 'gap_ms': gap, 'inference_us': (t1 - t0) / 1000, 'before': before, 'after': after,
                     'cpufreq_khz': freq, 'output_finite': bool(np.isfinite(np.asarray(y)).all())}
                trials.append(t)
                f.write(json.dumps(t) + '\n')
    finally:
        backend.close()
    summary = {'utc_start': start, 'utc_end': datetime.now(timezone.utc).isoformat(), 'gaps_ms': list(GAPS_MS),
               'trials_per_gap': TRIALS_PER_GAP, 'order_seed': ORDER_SEED, 'warmup_calls': WARMUP,
               'npu_power_dir': str(power), 'model_file': a.model, 'model_sha256': sha(a.model),
               'core_mask': a.core_mask, 'runtime_library': getattr(backend, 'runtime_library', None),
               'runtime_version': getattr(backend, 'runtime_version', None),
               'cpus_requested': requested, 'cpus_allowed': allowed,
               'all_outputs_finite': all(t['output_finite'] for t in trials),
               'trials_sha256': sha(out / 'trials.jsonl'), 'per_gap': summarize(trials),
               'labels': {'inference_us': 'synchronous call wall time (perf_counter_ns), not accelerator time',
                          'status': 'kernel runtime PM status of the NPU device, not power'},
               'script_sha256': sha(__file__), 'numpy_version': np.__version__, **git_provenance(),
               'host': host_provenance(), 'thread_env': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS',)}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({g: {k: v[k] for k in ('n', 'suspended_before')} | {'median_us': v['inference_us']['median']}
                      for g, v in summary['per_gap'].items()}, indent=2))


if __name__ == '__main__':
    main()
