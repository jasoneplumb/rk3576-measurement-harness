#!/usr/bin/env python3
"""Issue #25 analysis (docs/preregistration-multicontext-processes.md): the
ResNet50 multicontext arm matrix in thread mode vs --processes mode,
evaluated against the pre-registered predictions. Stdlib only, so it runs on
the host over the pulled board results. Throughputs are multicontext_
experiment's own (validated requests over the arm execution's host window);
all host-observed, none device-side evidence.

  --runs DIR   results_board_multicontext_modes_runs (schedule.txt, p<pass>_<mode>/)
  --out FILE   the JSON report
"""
import argparse
import json
from pathlib import Path

SEPARATE, CONTROL, SINGLE = 'arm3_core0_core1', 'arm5_core0_core0_control', 'arm1_core0'
CPUS = [4, 5, 6, 7]
RUNTIME_PATH = '/usr/lib/librknnrt.so'
# registered rules
P1_BAND = (1.32, 1.52)         # processes-mode separate/control: #18's Python processes 1.417, +-0.10
P2_MIN_GAIN = 0.15             # processes ratio - threads ratio, same pass
P3_BAND = (1.05, 1.25)         # thread-mode separate/control: #17's 1.156 / 1.139 (comparability check)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def invocation(d):
    """One invocation's quantities and integrity, from its three artifacts."""
    run = json.loads((d / 'run.json').read_text())
    analysis = json.loads((d / 'analysis.json').read_text())
    rows = jsonl(d / 'requests.jsonl')
    per_arm = analysis['per_arm']
    t = {arm: v['median_throughput_rps'] for arm, v in per_arm.items()}
    reps = {arm: [m['throughput_rps'] for m in v['repeats']] for arm, v in per_arm.items()}
    procs = [p for e in (run.get('executions') or []) for p in e['processes']]
    mode = run['configuration']['execution_mode']
    integrity = {
        'all_correct': all(r['correct'] for r in rows), 'requests': len(rows),
        'git_commit': run.get('git_commit'), 'git_dirty': run.get('git_dirty'),
        'cpus_allowed': run.get('cpus_allowed'),
        'runtime_library': (run['backend'] or {}).get('runtime_library'),
        'workers': len(procs),
        'workers_on_cpus': all(p['cpus_allowed'] == CPUS for p in procs),
        'workers_monotonic': all(p['clock'] == 'clock_gettime(CLOCK_MONOTONIC)' for p in procs),
        'protocol': (run['configuration']['warmup_per_context'], run['configuration']['requests_per_context'],
                     run['configuration']['repeats'], run['configuration']['atol'], run['configuration']['rtol']),
    }
    expected_requests = sum(len(m) for m in run['configuration']['arm_masks'].values()) * 200 * 3
    integrity['valid'] = bool(
        integrity['all_correct'] and integrity['requests'] == expected_requests and integrity['git_dirty'] is False
        and integrity['cpus_allowed'] == CPUS and (integrity['runtime_library'] or {}).get('path') == RUNTIME_PATH
        and integrity['protocol'] == (30, 200, 3, 0.06, 0.0)
        and (mode == 'threads' or (integrity['workers_on_cpus'] and integrity['workers_monotonic']
                                   and integrity['workers'] == sum(len(m) for m in run['configuration']
                                                                  ['arm_masks'].values()) * 3)))
    return {'dir': str(d), 'mode': mode, 'seed': run['configuration']['seed'], 'median_throughput_rps': t,
            'per_repeat_throughput_rps': reps,
            'separate_vs_control': t[SEPARATE] / t[CONTROL],
            'comparisons': analysis['comparisons'],
            'p50_us': {arm: v['median_p50_us'] for arm, v in per_arm.items()},
            'fairness': {arm: [m.get('fairness') for m in v['repeats']] for arm, v in per_arm.items()},
            'integrity': integrity}


MISSING_EVIDENCE = (KeyError, TypeError, ZeroDivisionError, IndexError, ValueError)


def guarded(check, *args):
    try:
        ok, detail = check(*args)
    except MISSING_EVIDENCE as e:
        return {'pass': False, 'detail': f'evidence missing: {e!r}'}
    return {'pass': bool(ok), 'detail': detail}


def evaluate(by):
    """by: {(pass, mode): invocation(...)}. PASS only if a prediction holds
    in every pass; missing evidence fails."""
    passes = sorted({p for p, _ in by})
    out = {}

    def per_pass(name, fn):
        res = {str(p): guarded(fn, p) for p in passes}
        out[name] = {'per_pass': res, 'result': 'PASS' if res and all(v['pass'] for v in res.values()) else 'FAIL'}

    def p1(p):
        r = by[(p, 'processes')]['separate_vs_control']
        return P1_BAND[0] <= r <= P1_BAND[1], {'ratio': r, 'band': P1_BAND}

    def p2(p):
        rp, rt = by[(p, 'processes')]['separate_vs_control'], by[(p, 'threads')]['separate_vs_control']
        return rp - rt >= P2_MIN_GAIN, {'processes': rp, 'threads': rt, 'gain': rp - rt, 'min_gain': P2_MIN_GAIN}

    def p3(p):
        r = by[(p, 'threads')]['separate_vs_control']
        return P3_BAND[0] <= r <= P3_BAND[1], {'ratio': r, 'band': P3_BAND}

    def p4(p):
        reps = by[(p, 'processes')]['per_repeat_throughput_rps']
        return min(reps[SEPARATE]) > max(reps[CONTROL]), {'separate': reps[SEPARATE], 'control': reps[CONTROL]}

    def valid(p):
        detail = {m: by[(p, m)]['integrity'] for m in ('threads', 'processes')}
        return all(v['valid'] for v in detail.values()), detail

    for name, fn in (('P1_processes_near_18', p1), ('P2_processes_above_threads', p2),
                     ('P3_threads_reproduce_17', p3), ('P4_processes_repeats_separate', p4),
                     ('V_integrity', valid)):
        per_pass(name, fn)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    root = Path(a.runs)
    by, errors = {}, {}
    for line in (root / 'schedule.txt').read_text().splitlines():
        ps, mode, _ = line.split()
        try:
            by[(int(ps), mode)] = invocation(root / f'p{ps}_{mode}')
        except (OSError, ValueError, KeyError) as e:      # a failed invocation is a finding: its predictions FAIL
            errors[f'p{ps}_{mode}'] = repr(e)
    report = {'invocations': {f'p{p}_{m}': v for (p, m), v in sorted(by.items())}, 'errors': errors,
              'predictions': evaluate(by),
              'labels': {'throughput': 'validated requests per second over the host window of an arm execution '
                                       '(multicontext_experiment.arm_metrics); host-observed only',
                         'p50_us': 'synchronous call wall time per request, not NPU execution time'}}
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    for k, v in report['invocations'].items():
        t = v['median_throughput_rps']
        print(f"{k:12} sep/ctl {v['separate_vs_control']:.3f} | " + ' '.join(f'{arm[:4]} {x:.1f}' for arm, x in t.items())
              + f" | valid {v['integrity']['valid']}")
    print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))
    if errors:
        print(f'errors: {errors}')


if __name__ == '__main__':
    main()
