#!/usr/bin/env python3
"""Issue #24 analysis (docs/preregistration-resnet50-bimodality.md): is the
bimodal single-context ResNet50 call time (~26.5 vs ~33.5 ms in #17) set by
where the submitting thread runs (A72 vs A53), at what CPU frequency, and at
what DDR frequency (P6/P7, formulated after tooling smoke 2)? Stdlib only (percentiles and the summary verifier from recompute_summary.py),
so it runs on the host over the pulled board results.

inference_us is synchronous call wall time, never NPU execution time. Per-call
CPU and frequencies (the calling thread's CPU and its policy, the DDR
controller's and the NPU's devfreq) are read just before and just after each
timed call (benchmark.py --record-placement), outside it. Every governor is
uncontrolled: frequencies are observed, never set.

  --runs DIR   results_board_rn50_bimodality_runs (schedule.txt, p<pass>_<arm>/)
  --out FILE   the JSON report
"""
import argparse
import json
import math
from pathlib import Path

from recompute_summary import percentile, verify

# --- registered constants (docs/preregistration-resnet50-bimodality.md) -----------
ARM_CPUS = {'U': None, 'A72': [4, 5, 6, 7], 'A53': [0, 1, 2, 3], 'A72c': [4, 5, 6, 7]}
ARM_WARMUP = {'U': 30, 'A72': 30, 'A53': 30, 'A72c': 0}   # A72c: cold start, catches the DDR ramp
ALL_CPUS = list(range(8))
CLUSTERS = {'a53': frozenset(range(0, 4)), 'a72': frozenset(range(4, 8))}
ARM_CLUSTER = {'A72': 'a72', 'A53': 'a53'}       # P1-P3, P5: the warm pinned arms
MAX_KHZ = {'a53': 2016000, 'a72': 2208000}       # scaling_available_frequencies maxima
# P6/P7 (formulated after tooling smoke 2, see the pre-registration): DDR level
DDR_LOW_HZ, DDR_HIGH_HZ = 1320000000, 2736000000
COLD_SKIP = 5               # A72c: the first 5 calls of each run are cold-start, excluded from P6/P7
MIN_DDR_GROUP = 10          # P6: each DDR level needs >= 10 calls in an (arm, cluster) group
P7_PREDICTED_SLOW = {('a72', DDR_HIGH_HZ): False, ('a72', DDR_LOW_HZ): True,
                     ('a53', DDR_HIGH_HZ): True, ('a53', DDR_LOW_HZ): True}
P7_PURITY = 0.90            # P7: >= 90% of each tested (arm, cluster, DDR) group in its predicted mode
ANSWER_COVERAGE = 0.90      # closing rule: P7's tested groups cover >= 90% of cluster-resident calls
MODE_SPLIT_US = 30000.0     # midpoint of #17's modes (26.5 / 33.5 ms): fast below, slow at or above
MIN_SIDE = 0.05             # bimodality: each side of the split holds >= 5% of calls
MIN_DELTA_US = 3000.0       # ... the two sides' medians differ by >= 3 ms
MAX_VALLEY = 0.05           # ... and <= 5% of calls lie in the middle half between those medians
MIN_GROUP = 30              # P4: a cluster-resident group is evaluated only with >= 30 calls
MODE_IMPURITY = 0.10        # P4: at most 10% of a group's calls in the other cluster's mode
MAX_FREQ_SHARE = 0.90       # P5: >= 90% of a pinned arm's calls start at the policy maximum
REGISTERED_SHA256 = {
    'model_sha256': '0f754bf5fd0e6146c0a2c9a74e35dd5a9d2ec1d64cc23bc700ad90d51b6df120',
    'input_sha256': 'e912d821e6d8c0f11b968f91c443a28cd2164856aae7722551bba5a0f86a394c',
    'reference_sha256': 'd1ea19f0c757a0d8f275942775493e15e6816e4ce1fbd3457c00e8c9ab3c405e'}


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dist(values):
    s = sorted(values)
    if not s:
        return None
    return {'n': len(s), 'median': percentile(s, 50), 'p5': percentile(s, 5), 'p95': percentile(s, 95),
            'min': s[0], 'max': s[-1]}


# --- the bimodality rule (pure) --------------------------------------------------

def two_medians_split(s, min_side=MIN_SIDE):
    """Optimal 1-D two-medians split of sorted values: the index k minimizing
    the sum of absolute deviations of s[:k] and s[k:] from their own medians,
    each side holding >= min_side of the values (ties: the smallest k). L1,
    not squared error, so a few very long calls cannot pull the split onto
    themselves."""
    n = len(s)
    kmin = max(1, math.ceil(min_side * n))
    if n < 2 * kmin:
        return None
    prefix = [0.0]
    for v in s:
        prefix.append(prefix[-1] + v)

    def sad(i, j):              # sum |v - median| over s[i:j]; the middle element of an odd run adds 0
        h = (j - i) // 2
        return (prefix[j] - prefix[j - h]) - (prefix[i + h] - prefix[i])
    return min(range(kmin, n - kmin + 1), key=lambda k: (sad(0, k) + sad(k, n), k))


def bimodality(values):
    """Registered rule: split by two_medians_split; bimodal iff the two sides'
    medians differ by >= MIN_DELTA_US and at most MAX_VALLEY of all calls lie
    in the middle half of the interval between those medians (a valley)."""
    s = sorted(values)
    k = two_medians_split(s)
    if k is None:
        return None
    lo, hi = percentile(s[:k], 50), percentile(s[k:], 50)
    delta = hi - lo
    band = (lo + delta / 4, hi - delta / 4)
    valley = sum(band[0] <= v <= band[1] for v in s) / len(s)
    return {'n': len(s), 'split_index': k, 'lo_fraction': k / len(s), 'median_lo_us': lo, 'median_hi_us': hi,
            'delta_us': delta, 'valley_band_us': list(band), 'valley_fraction': valley,
            'bimodal': delta >= MIN_DELTA_US and valley <= MAX_VALLEY}


# --- per-call placement (pure) ---------------------------------------------------

def cluster_of(cpu):
    return next((name for name, cpus in CLUSTERS.items() if cpu in cpus), None)


def residence(row):
    """A call's cluster: where its thread was both just before and just after
    the call; 'migrated' when those differ, 'unknown' when not recorded."""
    a, b = cluster_of(row.get('cpu_before')), cluster_of(row.get('cpu_after'))
    if a is None or b is None:
        return 'unknown'
    return a if a == b else 'migrated'


def slow_fraction(values):
    """Fraction of calls in the slow mode (>= MODE_SPLIT_US)."""
    return sum(v >= MODE_SPLIT_US for v in values) / len(values) if values else None


def grouped(rows, key):
    """Descriptive: call time distribution and slow-mode fraction per value of
    key(row), keyed by its string form."""
    groups = {}
    for r in rows:
        groups.setdefault(str(key(r)), []).append(r['inference_us'])
    return {k: {**dist(v), 'slow_fraction': slow_fraction(v)} for k, v in sorted(groups.items())}


def by_residence(rows):
    return grouped(rows, residence)


def describe_placement(rows):
    """Descriptive: call time per (residence, CPU frequency before the call),
    and per DDR and NPU devfreq before the call."""
    return {'residence_x_cpu_khz': grouped(rows, lambda r: f"{residence(r)}@{r.get('cpu_khz_before')}"),
            'ddr_hz_before': grouped(rows, lambda r: r.get('ddr_hz_before')),
            'npu_hz_before': grouped(rows, lambda r: r.get('npu_hz_before'))}


def max_freq_share(rows, cluster):
    """Fraction of calls whose CPU's policy was at its maximum frequency just
    before the call."""
    return sum(r.get('cpu_khz_before') == MAX_KHZ[cluster] for r in rows) / len(rows) if rows else None


# --- one arm invocation ----------------------------------------------------------

def residency_summary(d):
    """Descriptive OS counters over the invocation (scripts/residency.py
    delta): devfreq and cpufreq time shares. Not power."""
    p = d / 'residency_delta.json'
    if not p.exists():
        return None
    delta = json.loads(p.read_text())
    return {'elapsed_s': delta['elapsed_s'],
            'devfreq_hz_share': {dev: {hz: v['share'] for hz, v in rec['hz'].items()}
                                 for dev, rec in delta['devfreq'].items() if dev in ('dmc', '27700000.npu')},
            'cpufreq_khz_share': {pol: {khz: v['share'] for khz, v in rec['khz'].items()}
                                  for pol, rec in delta['cpufreq'].items()},
            'npu_runtime_pm': next((v for k, v in delta['runtime_pm'].items() if k.endswith('.npu')), None)}


def arm_run(d, arm):
    summary = json.loads((d / 'rknn_summary.json').read_text())
    rows = jsonl(d / 'rknn_samples.jsonl')
    ok, mismatches = verify(d)
    calls = [r['inference_us'] for r in rows]
    want = ARM_CPUS[arm]
    integrity = {
        'all_correct': summary['all_correct'], 'git_commit': summary.get('git_commit'),
        'git_dirty': summary.get('git_dirty'), 'recompute_ok': ok, 'recompute_mismatches': mismatches[:10],
        'placement_recorded': summary.get('placement_recorded'),
        'cpus_requested': summary.get('cpus_requested'), 'cpus_allowed': summary.get('cpus_allowed'),
        # unpinned means not requested and free to run on all eight CPUs
        'affinity_as_registered': (summary.get('cpus_requested') == want
                                   and summary.get('cpus_allowed') == (want or ALL_CPUS)),
        'sha256_as_registered': all(summary.get(k) == v for k, v in REGISTERED_SHA256.items()),
        'protocol_as_registered': (summary.get('warmup'), summary.get('iterations'), summary.get('repeats'))
                                  == (ARM_WARMUP[arm], 200, 3),
        'runtime_library': summary.get('runtime_library'),
        'max_abs_error': sorted({r['max_abs_error'] for r in rows if r['max_abs_error'] is not None}),
    }
    integrity['valid'] = bool(integrity['all_correct'] and integrity['git_dirty'] is False and ok
                              and integrity['placement_recorded'] and integrity['affinity_as_registered']
                              and integrity['sha256_as_registered'] and integrity['protocol_as_registered'])
    out = {'dir': str(d), 'arm': arm, 'integrity': integrity, 'calls': calls, 'rows': rows,
           'inference_us': dist(calls), 'run_medians_us': summary['run_inference_median_us'],
           'bimodality': bimodality(calls), 'by_residence': by_residence(rows),
           'placement': describe_placement(rows), 'residency': residency_summary(d),
           'cpufreq_pre': summary.get('cpufreq_pre'), 'cpufreq_post': summary.get('cpufreq_post'),
           'utc': summary.get('utc')}
    if arm in ARM_CLUSTER:
        out['max_freq_share'] = max_freq_share(rows, ARM_CLUSTER[arm])
    return out


# --- predictions (pre-registered) --------------------------------------------------

MISSING_EVIDENCE = (KeyError, TypeError, ZeroDivisionError, IndexError, ValueError)


def guarded(check, *args):
    """One prediction check returning (ok, detail), ok True/False, or None for
    'not testable' -> {'pass', 'detail'}. Missing or malformed evidence fails
    the check and is recorded; it never raises past here."""
    try:
        ok, detail = check(*args)
    except MISSING_EVIDENCE as e:
        return {'pass': False, 'detail': f'evidence missing: {e!r}'}
    return {'pass': None if ok is None else bool(ok), 'detail': detail}


def overall(results):
    """PASS only if the prediction held in every pass; FAIL if it failed in
    any; NOT TESTABLE when no pass failed but at least one could not be tested."""
    verdicts = [v['pass'] for v in results.values()]
    if not verdicts or False in verdicts:
        return 'FAIL'
    return 'PASS' if all(verdicts) else 'NOT TESTABLE'


def p4_groups(rows):
    """P4 per pass, unpinned calls: each cluster-resident group with >=
    MIN_GROUP calls must be in that cluster's predicted mode (A72 fast, A53
    slow) for all but MODE_IMPURITY of its calls; None (not testable) when no
    group is large enough."""
    groups = {}
    for r in rows:
        res = residence(r)
        if res in CLUSTERS:
            groups.setdefault(res, []).append(r['inference_us'])
    detail, verdicts = {}, []
    for name, calls in sorted(groups.items()):
        sf = slow_fraction(calls)
        wrong = sf if name == 'a72' else 1 - sf
        tested = len(calls) >= MIN_GROUP
        ok = wrong <= MODE_IMPURITY
        detail[name] = {'n': len(calls), 'slow_fraction': sf, 'wrong_mode_fraction': wrong,
                        'tested': tested, 'ok': ok if tested else None}
        if tested:
            verdicts.append(ok)
    return (all(verdicts) if verdicts else None), detail


def median(values):
    return percentile(sorted(values), 50) if values else None


def ddr_groups(run):
    """{(cluster, DDR Hz before the call): call times} over one invocation's
    cluster-resident calls; A72c's first COLD_SKIP calls of each run are
    cold-start and excluded."""
    groups = {}
    for r in run['rows']:
        if run['arm'] == 'A72c' and r['iteration'] < COLD_SKIP:
            continue
        res = residence(r)
        if res in CLUSTERS:
            groups.setdefault((res, r.get('ddr_hz_before')), []).append(r['inference_us'])
    return groups


def p6_ddr_level(runs):
    """P6, one pass: in every (arm, cluster) group with >= MIN_DDR_GROUP calls
    at both DDR_LOW_HZ and DDR_HIGH_HZ, the median call at the low level
    exceeds the median at the high level by >= MIN_DELTA_US. None (not
    testable) when no group has both levels."""
    detail, verdicts = {}, []
    for run in runs:
        g = ddr_groups(run)
        for cluster in sorted(CLUSTERS):
            lo, hi = g.get((cluster, DDR_LOW_HZ), []), g.get((cluster, DDR_HIGH_HZ), [])
            if not (lo or hi):
                continue
            rec = {'n_low': len(lo), 'n_high': len(hi), 'median_low_us': median(lo), 'median_high_us': median(hi),
                   'tested': len(lo) >= MIN_DDR_GROUP and len(hi) >= MIN_DDR_GROUP}
            if rec['tested']:
                rec['ok'] = rec['median_low_us'] - rec['median_high_us'] >= MIN_DELTA_US
                verdicts.append(rec['ok'])
            detail[f"{run['arm']}/{cluster}"] = rec
    return (all(verdicts) if verdicts else None), detail


def p7_cluster_and_ddr(runs):
    """P7, one pass: every (arm, cluster, DDR level) group with >= MIN_GROUP
    calls and a predicted mode (P7_PREDICTED_SLOW; A72 at the high DDR level
    fast, every other combination slow) has >= P7_PURITY of its calls in that
    mode. None (not testable) when no group is large enough."""
    groups, verdicts, resident, tested = {}, [], 0, 0
    for run in runs:
        for (cluster, hz), calls in sorted(ddr_groups(run).items(), key=str):
            resident += len(calls)
            slow = P7_PREDICTED_SLOW.get((cluster, hz))
            if slow is None:
                continue
            sf = slow_fraction(calls)
            rec = {'n': len(calls), 'predicted': 'slow' if slow else 'fast', 'median_us': median(calls),
                   'in_predicted_mode': sf if slow else 1 - sf, 'tested': len(calls) >= MIN_GROUP}
            if rec['tested']:
                rec['ok'] = rec['in_predicted_mode'] >= P7_PURITY
                verdicts.append(rec['ok'])
                tested += len(calls)
            groups[f"{run['arm']}/{cluster}@{hz}"] = rec
    # coverage: the share of the pass's cluster-resident calls that tested groups explain
    return (all(verdicts) if verdicts else None), {'groups': groups,
                                                   'coverage': tested / resident if resident else None}


def answered(predictions):
    """The registered rule for closing #24: the bimodality is explained when
    either the cluster alone accounts for it (P1-P4 all PASS), or cluster and
    DDR level together do (P7 PASS with its tested groups covering >=
    ANSWER_COVERAGE of the cluster-resident calls in every pass)."""
    cluster_only = all(predictions[k]['result'] == 'PASS' for k in (
        'P1_a72_unimodal', 'P2_a53_unimodal', 'P3_placement_sets_mode', 'P4_unpinned_mode_follows_cluster'))
    p7 = predictions['P7_cluster_and_ddr_predict_mode']
    coverage = [v['detail'].get('coverage') if isinstance(v['detail'], dict) else None
                for v in p7['per_pass'].values()]
    cluster_and_ddr = (p7['result'] == 'PASS' and bool(coverage)
                       and all(c is not None and c >= ANSWER_COVERAGE for c in coverage))
    return {'cluster_only': cluster_only, 'cluster_and_ddr': cluster_and_ddr, 'p7_coverage_per_pass': coverage,
            'answered': cluster_only or cluster_and_ddr}


def evaluate(runs):
    by = {(r['pass'], r['arm']): r for r in runs}
    passes = sorted({r['pass'] for r in runs})
    out = {}

    def per_pass(name, fn):
        res = {str(p): guarded(fn, p) for p in passes}
        out[name] = {'per_pass': res, 'result': overall(res)}

    def unimodal(arm):
        def check(p):
            b = by[(p, arm)]['bimodality']
            return not b['bimodal'], b
        return check

    def p3(p):
        a72, a53 = by[(p, 'A72')]['inference_us']['median'], by[(p, 'A53')]['inference_us']['median']
        return a72 < MODE_SPLIT_US <= a53, {'a72_median_us': a72, 'a53_median_us': a53, 'split_us': MODE_SPLIT_US}

    def p4(p):
        return p4_groups(by[(p, 'U')]['rows'])

    def p5(p):
        detail = {arm: by[(p, arm)]['max_freq_share'] for arm in ARM_CLUSTER}
        return all(v >= MAX_FREQ_SHARE for v in detail.values()), detail

    def in_pass(p):
        return [r for r in runs if r['pass'] == p]

    for name, fn in (('P1_a72_unimodal', unimodal('A72')), ('P2_a53_unimodal', unimodal('A53')),
                     ('P3_placement_sets_mode', p3), ('P4_unpinned_mode_follows_cluster', p4),
                     ('P5_pinned_at_max_frequency', p5),
                     ('P6_ddr_level_sets_call_time', lambda p: p6_ddr_level(in_pass(p))),
                     ('P7_cluster_and_ddr_predict_mode', lambda p: p7_cluster_and_ddr(in_pass(p)))):
        per_pass(name, fn)
    return out


def pooled(runs):
    """Descriptive, both passes pooled per arm."""
    out = {}
    for arm in ARM_CPUS:
        rs = [r for r in runs if r['arm'] == arm]
        calls = [c for r in rs for c in r.get('calls', [])]
        rows = [row for r in rs for row in r.get('rows', [])]
        if calls:
            out[arm] = {'inference_us': dist(calls), 'bimodality': bimodality(calls),
                        'by_residence': by_residence(rows), 'placement': describe_placement(rows)}
    return out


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
    report = {'runs': [{k: v for k, v in r.items() if k not in ('calls', 'rows')} for r in runs],
              'pooled': pooled(runs), 'predictions': predictions, 'question_answered': answered(predictions),
              'all_runs_valid': all(r['integrity']['valid'] for r in runs),
              'labels': {'inference_us': 'synchronous RKNNLite.inference call wall time (perf_counter_ns), '
                                         'not NPU execution time',
                         'cpu_before/after': 'calling thread CPU just before/after the timed call (procfs), '
                                             'outside it; migration inside the call is not observed',
                         'cpu_khz_before': "scaling_cur_freq of that CPU's policy; governor ondemand, "
                                           'uncontrolled',
                         'ddr_hz_before/npu_hz_before': 'devfreq cur_freq of the DDR controller (dmc) and the '
                                                        'NPU just before the call; governors uncontrolled'}}
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    for r in runs:
        if 'error' in r:
            print(f"p{r['pass']} {r['arm']:<4} ERROR {r['error']}")
            continue
        b, d = r['bimodality'], r['inference_us']
        print(f"p{r['pass']} {r['arm']:<4} median {d['median'] / 1e3:.2f} ms p5 {d['p5'] / 1e3:.2f} "
              f"p95 {d['p95'] / 1e3:.2f} | bimodal {b['bimodal']} (delta {b['delta_us'] / 1e3:.2f} ms, "
              f"valley {b['valley_fraction']:.3f}) | valid {r['integrity']['valid']} | "
              + ' '.join(f"{k} {v['n']}@{v['median'] / 1e3:.2f}" for k, v in r['by_residence'].items()))
    print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))
    print(json.dumps(report['question_answered']))


if __name__ == '__main__':
    main()
