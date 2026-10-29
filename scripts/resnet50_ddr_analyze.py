#!/usr/bin/env python3
"""Issue #41 analysis (docs/preregistration-resnet50-ddr.md): is the DDR dmc
level a second, causal route into the ~33.5 ms single-context ResNet50 call on
an A72? The dmc devfreq is pinned (min_freq = max_freq) at 1320 and 2736 MHz,
with a dmc_ondemand control, all on CPUs 4-7 with the A72 policy at the
performance governor. Stdlib only (percentiles and the summary verifier from
recompute_summary.py, the registered bimodality rule and helpers from
resnet50_bimodality_analyze.py), so it runs on the host over the pulled board
results.

inference_us is synchronous call wall time, never NPU execution time. The DDR
level per call is the devfreq cur_freq read just before and just after each
timed call (benchmark.py --record-placement), outside it. A pin that did not
hold on every call is a failed manipulation: the run is invalid, never a
prediction outcome.

  --runs DIR   results_board_rn50_ddr_runs (schedule.txt, p<pass>_<arm>/)
  --out FILE   the JSON report
"""
import argparse
import json
from pathlib import Path

from recompute_summary import verify
from resnet50_bimodality_analyze import (DDR_HIGH_HZ, DDR_LOW_HZ, MIN_DELTA_US, MODE_SPLIT_US, REGISTERED_SHA256,
                                         bimodality, by_residence, describe_placement, dist, guarded, jsonl,
                                         max_freq_share, overall, residency_summary)

# --- registered constants (docs/preregistration-resnet50-ddr.md) -------------------
ARM_DDR = {'D1320': DDR_LOW_HZ, 'D2736': DDR_HIGH_HZ, 'DO': None}   # DO: dmc_ondemand control, no pin
PINNED_CPUS = [4, 5, 6, 7]          # every arm submits from the A72 cluster
PROTOCOL = (30, 200, 3)             # warm-up, iterations, repeats — all arms
CPU_POLICY = 'policy4'              # the A72 policy, set to performance for the whole run
CPU_GOVERNOR = 'performance'
P4_HIGH_SHARE = 0.95                # P4: >= 95% of the control's calls read DDR 2736 MHz before the call
P5_MAX_FREQ_SHARE = 0.99            # P5: >= 99% of every arm's calls start at the A72 maximum (2208 MHz)


def ddr_pin_held(rows, hz):
    """Validity, pinned arms: every call read the pinned level both before and
    after the timed call. None (no constraint) for the unpinned control."""
    if hz is None:
        return None
    return bool(rows) and all(r.get('ddr_hz_before') == hz and r.get('ddr_hz_after') == hz for r in rows)


def cpu_governor_as_registered(summary):
    """Validity: the A72 policy read the performance governor in the summary's
    cpufreq snapshots taken before and after the measurement."""
    return all((summary.get(k) or {}).get(CPU_POLICY, {}).get('governor') == CPU_GOVERNOR
               for k in ('cpufreq_pre', 'cpufreq_post'))


def high_ddr_share(rows):
    """Fraction of calls that read DDR_HIGH_HZ just before the call (P4)."""
    return sum(r.get('ddr_hz_before') == DDR_HIGH_HZ for r in rows) / len(rows) if rows else None


# --- one arm invocation ----------------------------------------------------------

def arm_run(d, arm):
    summary = json.loads((d / 'rknn_summary.json').read_text())
    rows = jsonl(d / 'rknn_samples.jsonl')
    ok, mismatches = verify(d)
    calls = [r['inference_us'] for r in rows]
    integrity = {
        'all_correct': summary['all_correct'], 'git_commit': summary.get('git_commit'),
        'git_dirty': summary.get('git_dirty'), 'recompute_ok': ok, 'recompute_mismatches': mismatches[:10],
        'placement_recorded': summary.get('placement_recorded'),
        'cpus_requested': summary.get('cpus_requested'), 'cpus_allowed': summary.get('cpus_allowed'),
        'affinity_as_registered': (summary.get('cpus_requested') == PINNED_CPUS
                                   and summary.get('cpus_allowed') == PINNED_CPUS),
        'sha256_as_registered': all(summary.get(k) == v for k, v in REGISTERED_SHA256.items()),
        'protocol_as_registered': (summary.get('warmup'), summary.get('iterations'),
                                   summary.get('repeats')) == PROTOCOL,
        'cpu_governor_as_registered': cpu_governor_as_registered(summary),
        'ddr_pin_held': ddr_pin_held(rows, ARM_DDR[arm]),
        'runtime_library': summary.get('runtime_library'),
        'max_abs_error': sorted({r['max_abs_error'] for r in rows if r['max_abs_error'] is not None}),
    }
    integrity['valid'] = bool(integrity['all_correct'] and integrity['git_dirty'] is False and ok
                              and integrity['placement_recorded'] and integrity['affinity_as_registered']
                              and integrity['sha256_as_registered'] and integrity['protocol_as_registered']
                              and integrity['cpu_governor_as_registered']
                              and integrity['ddr_pin_held'] is not False)
    return {'dir': str(d), 'arm': arm, 'integrity': integrity, 'calls': calls, 'rows': rows,
            'inference_us': dist(calls), 'run_medians_us': summary['run_inference_median_us'],
            'bimodality': bimodality(calls), 'by_residence': by_residence(rows),
            'placement': describe_placement(rows), 'high_ddr_share': high_ddr_share(rows),
            'max_freq_share': max_freq_share(rows, 'a72'), 'residency': residency_summary(d),
            'cpufreq_pre': summary.get('cpufreq_pre'), 'cpufreq_post': summary.get('cpufreq_post'),
            'utc': summary.get('utc')}


# --- predictions (pre-registered) --------------------------------------------------

def evaluate(runs):
    by = {(r['pass'], r['arm']): r for r in runs}
    passes = sorted({r['pass'] for r in runs})
    out = {}

    def per_pass(name, fn):
        res = {str(p): guarded(fn, p) for p in passes}
        out[name] = {'per_pass': res, 'result': overall(res)}

    def medians(p):
        return by[(p, 'D1320')]['inference_us']['median'], by[(p, 'D2736')]['inference_us']['median']

    def p1(p):
        low, high = medians(p)
        return low - high >= MIN_DELTA_US, {'d1320_median_us': low, 'd2736_median_us': high,
                                            'delta_us': low - high, 'min_delta_us': MIN_DELTA_US}

    def p2(p):
        detail = {arm: by[(p, arm)]['bimodality'] for arm in ('D1320', 'D2736')}
        return not any(b['bimodal'] for b in detail.values()), detail

    def p3(p):
        low, high = medians(p)
        return (low >= MODE_SPLIT_US and high < MODE_SPLIT_US), {
            'd1320_median_us': low, 'd2736_median_us': high, 'split_us': MODE_SPLIT_US}

    def p4(p):
        r = by[(p, 'DO')]
        share, med = r['high_ddr_share'], r['inference_us']['median']
        return (share >= P4_HIGH_SHARE and med < MODE_SPLIT_US), {
            'high_ddr_share': share, 'median_us': med}

    def p5(p):
        detail = {arm: by[(p, arm)]['max_freq_share'] for arm in ARM_DDR}
        return all(v is not None and v >= P5_MAX_FREQ_SHARE for v in detail.values()), detail

    for name, fn in (('P1_ddr_level_sets_call_time', p1), ('P2_pinned_arms_unimodal', p2),
                     ('P3_ddr_reproduces_the_modes', p3), ('P4_control_unchanged', p4),
                     ('P5_cpu_at_max', p5)):
        per_pass(name, fn)
    return out


def answered(predictions, all_runs_valid):
    """The registered rule for closing #41: the question is answered when all
    six invocations are valid and P1 and P3 each resolve to PASS or FAIL. The
    answer is yes (DDR level is a second, causal route) iff both PASS; P1 PASS
    with P3 FAIL is an effect that does not alone reproduce the slow mode."""
    p1 = predictions['P1_ddr_level_sets_call_time']['result']
    p3 = predictions['P3_ddr_reproduces_the_modes']['result']
    decided = {'PASS', 'FAIL'}
    return {'all_runs_valid': all_runs_valid, 'p1': p1, 'p3': p3,
            'answered': all_runs_valid and p1 in decided and p3 in decided,
            'ddr_second_route': p1 == 'PASS' and p3 == 'PASS',
            'effect_without_mode': p1 == 'PASS' and p3 == 'FAIL'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    root = Path(a.runs)
    runs = []
    for line in (root / 'schedule.txt').read_text().splitlines():
        ps, arm = line.split()
        try:
            run = arm_run(root / f'p{ps}_{arm}', arm)
        except (OSError, ValueError, KeyError) as e:     # a failed invocation is a finding, not a crash:
            run = {'arm': arm, 'error': repr(e), 'integrity': {'valid': False}}   # its predictions FAIL
        runs.append({'pass': int(ps), 'order': len(runs), **run})
    predictions = evaluate(runs)
    all_valid = all(r['integrity']['valid'] for r in runs)
    report = {'runs': [{k: v for k, v in r.items() if k not in ('calls', 'rows')} for r in runs],
              'predictions': predictions, 'question_answered': answered(predictions, all_valid),
              'all_runs_valid': all_valid,
              'labels': {'inference_us': 'synchronous RKNNLite.inference call wall time (perf_counter_ns), '
                                         'not NPU execution time',
                         'ddr_hz_before/after': 'devfreq cur_freq of the DDR controller (dmc) just before/after '
                                                'the timed call, outside it; pinned via min_freq = max_freq '
                                                'in the D1320/D2736 arms, dmc_ondemand in DO',
                         'cpu_khz_before': "scaling_cur_freq of the A72 policy; governor performance, "
                                           'set for the whole run and restored after',
                         'cpu_before/after': 'calling thread CPU just before/after the timed call (procfs), '
                                             'outside it; migration inside the call is not observed'}}
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    for r in runs:
        if 'error' in r:
            print(f"p{r['pass']} {r['arm']:<5} ERROR {r['error']}")
            continue
        b, d = r['bimodality'], r['inference_us']
        print(f"p{r['pass']} {r['arm']:<5} median {d['median'] / 1e3:.2f} ms p5 {d['p5'] / 1e3:.2f} "
              f"p95 {d['p95'] / 1e3:.2f} | bimodal {b['bimodal']} | pin_held {r['integrity']['ddr_pin_held']} | "
              f"valid {r['integrity']['valid']}")
    print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))
    print(json.dumps(report['question_answered']))


if __name__ == '__main__':
    main()
