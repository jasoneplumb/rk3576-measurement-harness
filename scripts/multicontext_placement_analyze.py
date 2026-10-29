#!/usr/bin/env python3
"""Issue #44 analysis (docs/preregistration-multicontext-placement.md): the
ResNet50 multicontext arm matrix UNPINNED in thread mode vs --processes mode,
with per-request placement (--record-placement), evaluated against the
pre-registered attribution rules. Stdlib only, so it runs on the host over the
pulled board results. Throughput is recomputed from requests.jsonl (validated
requests over the host window from first submit to last completion, the
arm_metrics definition); all host-observed, none device-side evidence.

  --runs DIR   results_board_multicontext_placement_runs (schedule.txt, p<pass>_<mode>/)
  --out FILE   the JSON report
"""
import argparse
import json
import statistics
from pathlib import Path

SEPARATE, CONTROL, SINGLE = 'arm3_core0_core1', 'arm5_core0_core0_control', 'arm1_core0'
MODES = ('threads', 'processes')
A53, A72 = frozenset(range(0, 4)), frozenset(range(4, 8))   # RK3576: CPUs 0-3 A53, 4-7 A72
BOARD_CPUS = A53 | A72
REGISTERED_SHA256 = {       # the artifacts the pre-registration pins (as resnet50_bimodality_analyze)
    'model_sha256': '0f754bf5fd0e6146c0a2c9a74e35dd5a9d2ec1d64cc23bc700ad90d51b6df120',
    'input_sha256': 'e912d821e6d8c0f11b968f91c443a28cd2164856aae7722551bba5a0f86a394c',
    'reference_sha256': 'd1ea19f0c757a0d8f275942775493e15e6816e4ce1fbd3457c00e8c9ab3c405e'}
RUNTIME_LIBRARY = {'path': '/usr/lib/librknnrt.so',
                   'sha256': 'd31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8'}
PLACEMENT_FIELDS = ('cpu_before', 'cpu_khz_before', 'ddr_hz_before', 'npu_hz_before',
                    'cpu_after', 'cpu_khz_after', 'ddr_hz_after', 'npu_hz_after')
# registered rules (fixed in the pre-registration)
SLOW_RPS = 60.0            # an arm-3 repeat is slow below this (between #17's ~55 and the pinned 63.0-67.0)
A53_MIN_FRACTION = 0.25    # a context attributes its repeat to the A53 cluster at/above this fraction
P2_BAND = (1.00, 1.07)     # clean-repeat processes/threads arm-3 ratio (#25 pinned: 1.024 / 1.035)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def request_on_a53(row):
    """True when either placement read saw the request's thread on an A53 CPU.
    None readings (probe unavailable) never count as A53."""
    return bool(({row.get('cpu_before'), row.get('cpu_after')} - {None}) & A53)


def repeat_record(rows):
    """One arm execution's throughput, speed class and placement attribution;
    rows: its request rows. Pure function, the registered classification."""
    window_s = (max(r['t_complete_ns'] for r in rows) - min(r['t_submit_ns'] for r in rows)) / 1e9
    validated = sum(1 for r in rows if r['correct'])
    rps = validated / window_s if window_s > 0 else None
    contexts = sorted({r['context_id'] for r in rows})
    frac = {}
    for c in contexts:
        ctx_rows = [r for r in rows if r['context_id'] == c]
        frac[c] = sum(1 for r in ctx_rows if request_on_a53(r)) / len(ctx_rows)
    return {'throughput_rps': rps,
            'slow': rps is not None and rps < SLOW_RPS,
            'a53_fraction': frac,
            'a53_attributed': max(frac.values()) >= A53_MIN_FRACTION,
            'validated': validated, 'requests': len(rows)}


def placement_complete(rows):
    """Every request carries all placement fields with a board CPU id in both reads."""
    return all(all(f in r for f in PLACEMENT_FIELDS)
               and r['cpu_before'] in BOARD_CPUS and r['cpu_after'] in BOARD_CPUS for r in rows)


def invocation(d):
    """One invocation's per-repeat records and integrity, from its artifacts."""
    run = json.loads((d / 'run.json').read_text())
    rows = jsonl(d / 'requests.jsonl')
    config = run['configuration']
    mode = config['execution_mode']
    per_arm = {arm: {rep: repeat_record([r for r in rows if r['arm'] == arm and r['repeat'] == rep])
                     for rep in sorted({r['repeat'] for r in rows if r['arm'] == arm})}
               for arm in config['arms']}
    procs = [p for e in (run.get('executions') or []) for p in e['processes']]
    contexts_per_repeat = sum(len(m) for m in config['arm_masks'].values())
    integrity = {
        'all_correct': all(r['correct'] for r in rows), 'requests': len(rows),
        'git_commit': run.get('git_commit'), 'git_dirty': run.get('git_dirty'),
        'unpinned': run.get('cpus_requested') is None,
        'record_placement': config.get('record_placement') is True,
        'placement_complete': placement_complete(rows),
        'artifacts_registered': all(run.get(k) == v for k, v in REGISTERED_SHA256.items()),
        'runtime_library': (run['backend'] or {}).get('runtime_library'),
        'workers': len(procs),
        'workers_monotonic': all(p['clock'] == 'clock_gettime(CLOCK_MONOTONIC)' for p in procs),
        'protocol': (config['warmup_per_context'], config['requests_per_context'],
                     config['repeats'], config['atol'], config['rtol']),
    }
    expected_requests = contexts_per_repeat * 200 * 3
    integrity['valid'] = bool(
        integrity['all_correct'] and integrity['requests'] == expected_requests
        and integrity['git_dirty'] is False and integrity['unpinned']
        and integrity['record_placement'] and integrity['placement_complete']
        and integrity['artifacts_registered'] and integrity['runtime_library'] == RUNTIME_LIBRARY
        and integrity['protocol'] == (30, 200, 3, 0.06, 0.0)
        and (mode == 'threads' or (integrity['workers_monotonic']
                                   and integrity['workers'] == contexts_per_repeat * 3)))
    return {'dir': str(d), 'mode': mode, 'seed': config['seed'],
            'arm3': per_arm[SEPARATE], 'per_arm': per_arm,
            'median_throughput_rps': {arm: statistics.median(
                rec['throughput_rps'] for rec in reps.values()) for arm, reps in per_arm.items()},
            'integrity': integrity}


MISSING_EVIDENCE = (KeyError, TypeError, ZeroDivisionError, IndexError, ValueError, statistics.StatisticsError)


def guarded(check, *args):
    try:
        ok, detail = check(*args)
    except MISSING_EVIDENCE as e:
        return {'pass': False, 'detail': f'evidence missing: {e!r}'}
    return {'pass': bool(ok), 'detail': detail}


def evaluate(by):
    """by: {(pass, mode): invocation(...)}. Per-pass rules PASS only if they
    hold in every pass; P3 is pooled over all passes. Missing evidence fails."""
    passes = sorted({p for p, _ in by})
    out = {}

    def per_pass(name, fn):
        res = {str(p): guarded(fn, p) for p in passes}
        out[name] = {'per_pass': res, 'result': 'PASS' if res and all(v['pass'] for v in res.values()) else 'FAIL'}

    def p1(p):
        detail = {m: {str(rep): {k: rec[k] for k in ('throughput_rps', 'slow', 'a53_fraction', 'a53_attributed')}
                      for rep, rec in by[(p, m)]['arm3'].items()} for m in MODES}
        ok = all(rec['slow'] == rec['a53_attributed'] for m in MODES for rec in by[(p, m)]['arm3'].values())
        return ok, detail

    def p2(p):
        med = {}
        for m in MODES:
            clean = [rec['throughput_rps'] for rec in by[(p, m)]['arm3'].values() if not rec['a53_attributed']]
            med[m] = statistics.median(clean)   # no clean repeat -> StatisticsError -> evidence missing
        ratio = med['processes'] / med['threads']
        return P2_BAND[0] <= ratio <= P2_BAND[1], {'clean_medians': med, 'ratio': ratio, 'band': list(P2_BAND)}

    def p3():
        counts = {m: sum(1 for p in passes for rec in by[(p, m)]['arm3'].values() if rec['a53_attributed'])
                  for m in MODES}
        return counts['threads'] > counts['processes'], {'a53_attributed_arm3_repeats': counts,
                                                         'pooled_over_passes': passes}

    def valid(p):
        detail = {m: by[(p, m)]['integrity'] for m in MODES}
        return all(v['valid'] for v in detail.values()), detail

    for name, fn in (('P1_placement_predicts_speed', p1), ('P2_residual_interpreter_effect', p2),
                     ('V_integrity', valid)):
        per_pass(name, fn)
    pooled = guarded(p3)
    out['P3_threads_more_a53'] = {'pooled': pooled, 'result': 'PASS' if pooled['pass'] else 'FAIL'}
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
              'rules': {'slow_rps': SLOW_RPS, 'a53_min_fraction': A53_MIN_FRACTION, 'p2_band': list(P2_BAND),
                        'clusters': {'a53': sorted(A53), 'a72': sorted(A72)}},
              'labels': {'throughput': 'validated requests per second over the host window of an arm '
                                       'execution; with --record-placement it includes the probe cost; '
                                       'host-observed only',
                         'a53_fraction': "fraction of a context's requests whose thread was seen on an "
                                         'A53 CPU in either placement read; placement is the submitting '
                                         "thread's CPU, never device-side evidence"}}
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    for k, v in report['invocations'].items():
        reps = ' '.join(f"{rec['throughput_rps']:.1f}{'S' if rec['slow'] else ''}"
                        f"{'/A53' if rec['a53_attributed'] else ''}" for rec in v['arm3'].values())
        print(f"{k:12} arm3 repeats [{reps}] | valid {v['integrity']['valid']}")
    print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))
    if errors:
        print(f'errors: {errors}')


if __name__ == '__main__':
    main()
