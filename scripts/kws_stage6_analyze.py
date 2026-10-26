#!/usr/bin/env python3
"""KWS Stage 6 analysis (issue #3, docs/preregistration-kws-stage6.md):
integrity, latency, and power-state residency per arm and pass, evaluated
against the pre-registered predictions; plus sub-experiment W. Stdlib only
(percentiles from recompute_summary.py), so it runs on the host over the
pulled board results. Energy is NOT measured: nothing here is power.

  --runs DIR   results_board_kws_stage6_runs (schedule.txt, p<pass>_<arm>/, w1/, w2/)
  --out FILE   the JSON report
"""
import argparse
import json
from pathlib import Path

from recompute_summary import percentile

SAMPLE_RATE = 16000
HOP = 640
ARM_CONFIG = {                 # arm -> (ALSA period samples, burst ms); I0 has no pipeline
    'A0': (320, 0), 'B200': (320, 200), 'B1000': (320, 1000), 'C200': (3200, 0), 'C1000': (16000, 0)}
CLUSTERS = {'a53': ('cpu0', 'cpu1', 'cpu2', 'cpu3'), 'a72': ('cpu4', 'cpu5', 'cpu6', 'cpu7')}
MIN_KHZ = '408000'
P5_BAND = 0.01                 # absolute share of the interval
P6_BAND = 0.01


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dist(values):
    s = sorted(values)
    if not s:
        return None
    return {'n': len(s), 'median': percentile(s, 50), 'p95': percentile(s, 95), 'p99': percentile(s, 99),
            'min': s[0], 'max': s[-1]}


# --- residency (pure) -----------------------------------------------------------

def cluster(delta, cpus):
    """Cluster aggregate of one residency delta: the mean share of the
    interval in each idle state and outside them over the cluster's CPUs,
    and idle-state entries per second summed over them. The scheduler moves
    the pinned threads between a cluster's cores, so per-core shares are not
    comparable across runs; the cluster aggregate is."""
    rows = [delta['cpuidle'][c] for c in cpus if c in delta['cpuidle']]
    if not rows:
        return None
    by_name = {}
    for r in rows:
        for s in r['states']:
            by_name.setdefault(s['name'], []).append(s['share'] or 0.0)
    return {'cpus': len(rows), 'state_share_mean': {k: sum(v) / len(v) for k, v in by_name.items()},
            'busy_share_mean': sum(r['busy_share'] for r in rows) / len(rows),
            'idle_entries_per_s': sum(r['entries_per_s'] for r in rows)}


def irq_rates(delta):
    """Interrupt lines grouped by what they serve; per second over the
    interval. dma: every dma-controller line, by line (the SAI's capture DMA
    is one of them)."""
    out = {'rk_timer': 0.0, 'arch_timer': 0.0, 'ipi': 0.0, 'dma': {}}
    for line, v in delta['interrupts'].items():
        if 'rk_timer' in v['desc']:
            out['rk_timer'] += v['per_s']
        elif 'arch_timer' in v['desc']:
            out['arch_timer'] += v['per_s']
        elif line.startswith('IPI'):
            out['ipi'] += v['per_s']
        elif 'dma-controller' in v['desc']:
            out['dma'][line] = {'count': v['count'], 'per_s': v['per_s']}
    out['total_per_s'] = delta['stat']['intr']['per_s']
    return out


def residency_metrics(delta):
    pol4 = delta['cpufreq'].get('policy4', {})
    npu = next((v for k, v in delta['runtime_pm'].items() if k.endswith('.npu')), None)
    dmc = delta['devfreq'].get('dmc', {})
    return {'elapsed_s': delta['elapsed_s'], 'clusters': {k: cluster(delta, c) for k, c in CLUSTERS.items()},
            'a72_khz_share': {k: v['share'] for k, v in pol4.get('khz', {}).items()},
            'a72_min_khz_share': (pol4.get('khz', {}).get(MIN_KHZ) or {}).get('share'),
            'a72_freq_transitions_per_s': (pol4['transitions'] / delta['elapsed_s']
                                           if pol4.get('transitions') is not None else None),
            'npu_active_share': npu['active_share'] if npu else None,
            'npu_runtime_pm': npu,
            'dmc_hz_share': {k: v['share'] for k, v in dmc.get('hz', {}).items()},
            'irq': irq_rates(delta), 'ctxt_per_s': delta['stat']['ctxt']['per_s']}


def main_thread_ctxt(delta):
    for p in delta.get('process', {}).values():
        if p.get('main_thread'):
            return p['main_thread']['voluntary_ctxt_switches']['per_s']
    return None


# --- one run --------------------------------------------------------------------

def sai_dma_check(irq, capture_samples, period):
    """Manipulation check of the ALSA period: the busiest dma-controller line
    must have fired once per period of captured samples (within 1% + 3)."""
    if not irq['dma']:
        return {'line': None, 'count': 0, 'expected': capture_samples / period, 'ok': False}
    line, v = max(irq['dma'].items(), key=lambda kv: kv[1]['count'])
    expected = capture_samples / period
    return {'line': line, 'count': v['count'], 'expected': expected,
            'ok': abs(v['count'] - expected) <= 0.01 * expected + 3}


def pipeline_run(d, arm):
    meta = json.loads((d / 'live_run.json').read_text())
    windows = jsonl(d / 'windows.jsonl')
    counters = meta['capture_meta']['counters']
    period, burst = ARM_CONFIG[arm]
    alsa = meta['capture_meta']['alsa'] or {}
    rec = json.loads((d / 'recompute.json').read_text()) if (d / 'recompute.json').exists() else None
    capture_samples = counters['capture_clock_end']
    res = residency_metrics(meta['residency_delta'])
    return {
        'dir': str(d), 'arm': arm, 'configuration': {
            'period_requested': period, 'period_negotiated': alsa.get('period_size'),
            'buffer_negotiated': alsa.get('buffer_size'), 'burst_ms': meta['burst_ms'],
            'pipe_capacity_bytes': meta['pipe_capacity_bytes'],
            'configured_as_registered': alsa.get('period_size') == period and (meta['burst_ms'] or 0) == burst},
        'integrity': {
            'frames': meta['frames'], 'windows': meta['windows'], 'capture_samples': capture_samples,
            'gap_samples': counters['adapter_gap_samples'], 'overrun_recoveries': counters['overrun_recoveries'],
            'queue_overflow_events': counters['queue_overflow_events'],
            'discontinuity_events': counters['discontinuity_events'],
            'loss_free': (counters['adapter_gap_samples'] == 0 and counters['queue_overflow_events'] == 0
                          and counters['discontinuity_events'] == 0 and capture_samples == meta['frames'] * 320),
            'recompute': None if rec is None else {k: rec[k] for k in (
                'windows_online', 'windows_offline', 'logits_bit_identical', 'states_identical',
                'decisions_identical', 'decisions')}},
        'latency_ms': {
            'sample_to_decision': dist([w['sample_to_decision_us'] / 1e3 for w in windows
                                        if w['sample_to_decision_us'] is not None]),
            'acq_to_decision': dist([w['acq_to_decision_us'] / 1e3 for w in windows])},
        'windows_without_capture_instant': sum(w['sample_to_decision_us'] is None for w in windows),
        'residency': res, 'evaluator_voluntary_ctxt_per_s': main_thread_ctxt(meta['residency_delta']),
        'sai_dma': sai_dma_check(res['irq'], capture_samples, period),
        'provenance': {k: meta.get(k) for k in ('git_commit', 'git_dirty', 'utc_start', 'utc_end', 'model_sha256',
                                                 'script_sha256', 'capture_binary_sha256', 'runtime_library',
                                                 'cpus_allowed', 'capture_cpus_allowed', 'cpufreq_pre')}}


def idle_run(d):
    return {'dir': str(d), 'arm': 'I0', 'residency': residency_metrics(json.loads((d / 'residency_delta.json').read_text()))}


# --- predictions (pre-registered; docs/preregistration-kws-stage6.md) ------------

def latency_bounds_ms(arm):
    """P2: the registered interval for the median sample-to-decision latency,
    with I the batching interval (B: the burst T; C: the ALSA period P).
    Window ends arrive every 40 ms, so a batch holds n = I / 40 ms of them,
    waiting (n - 1) * 40, ..., 40, 0 ms plus a phase phi in [0, 40) ms: phi
    = 0 for C (the period boundaries fall on the window grid), arbitrary
    but fixed within a run for B (the drain grid runs on CLOCK_MONOTONIC and
    drifts ~37 ppm against the capture clock). The median wait is then
    I/2 - 20 ms + phi, and queueing behind the batch's earlier windows only
    adds: [I/2 - 40, I/2 + I/4 + 20], the upper slack allowing ~I/4 of
    queueing (window compute up to ~20 ms at the lowest CPU frequency). A0:
    at most 20 ms."""
    period, burst = ARM_CONFIG[arm]
    if arm == 'A0':
        return 0.0, 20.0
    i = burst if burst else period / SAMPLE_RATE * 1000
    return i / 2 - 40, i / 2 + i / 4 + 20


MISSING_EVIDENCE = (KeyError, TypeError, ZeroDivisionError, IndexError, ValueError)


def guarded(check, *args):
    """Runs one prediction check (returning (ok, detail)) -> {'pass', 'detail'}.
    Missing or malformed evidence (an absent run, a zero baseline, an empty W
    summary) fails the check and is recorded; it never raises past here, so
    one bad input costs one prediction, not the report."""
    try:
        ok, detail = check(*args)
    except MISSING_EVIDENCE as e:
        return {'pass': False, 'detail': f'evidence missing: {e!r}'}
    return {'pass': bool(ok), 'detail': detail}


def overall(results):
    return 'PASS' if results and all(v['pass'] for v in results.values()) else 'FAIL'


def evaluate(runs, w_summaries):
    """Each prediction per pass, then overall: PASS only if it holds in every
    pass. A run missing its evidence makes the prediction FAIL for that pass
    (recorded, never skipped)."""
    by = {(r['pass'], r['arm']): r for r in runs}
    passes = sorted({r['pass'] for r in runs})
    out = {}

    def per_pass(name, fn):
        res = {str(p): guarded(fn, p) for p in passes}
        out[name] = {'per_pass': res, 'result': overall(res)}

    pipeline_arms = list(ARM_CONFIG)

    def p1(p):
        bad = [a for a in pipeline_arms if not (by[(p, a)]['integrity']['loss_free']
               and by[(p, a)]['integrity']['recompute']['logits_bit_identical']
               and by[(p, a)]['integrity']['recompute']['decisions_identical']
               and by[(p, a)]['configuration']['configured_as_registered'])]
        return not bad, {'failing_arms': bad}

    def p2(p):
        detail = {}
        for a in pipeline_arms:
            lo, hi = latency_bounds_ms(a)
            med = by[(p, a)]['latency_ms']['sample_to_decision']['median']
            detail[a] = {'median_ms': med, 'interval_ms': [lo, hi], 'ok': lo <= med <= hi}
        return all(v['ok'] for v in detail.values()), detail

    def p3(p):
        a0 = by[(p, 'A0')]['evaluator_voluntary_ctxt_per_s']
        detail = {a: {'per_s': by[(p, a)]['evaluator_voluntary_ctxt_per_s'],
                      'ratio_to_a0': by[(p, a)]['evaluator_voluntary_ctxt_per_s'] / a0} for a in pipeline_arms[1:]}
        return all(v['ratio_to_a0'] <= 0.6 for v in detail.values()), {'a0_per_s': a0, **detail}

    def p4(p):
        detail = {a: by[(p, a)]['sai_dma'] for a in pipeline_arms}
        return all(v['ok'] for v in detail.values()), detail

    def a72(p, a):
        return by[(p, a)]['residency']['clusters']['a72']

    def within_band(p, metric, band):
        base = metric(a72(p, 'A0'))
        detail = {a: {'value': metric(a72(p, a)), 'minus_a0': metric(a72(p, a)) - base}
                  for a in pipeline_arms[1:]}
        return all(abs(v['minus_a0']) <= band for v in detail.values()), {'a0': base, 'band': band, **detail}

    def p5(p):                     # the same windows are computed: busy share does not move
        return within_band(p, lambda c: c['busy_share_mean'], P5_BAND)

    def p6(p):                     # no deeper idle state to reach: cpu-sleep share does not move
        return within_band(p, lambda c: c['state_share_mean']['cpu-sleep'], P6_BAND)

    def p7(p):                     # batching removes wakeups
        detail = {a: a72(p, a)['idle_entries_per_s'] for a in ('A0', 'B1000', 'C1000')}
        return detail['C1000'] <= 0.6 * detail['A0'] and detail['B1000'] < detail['A0'], detail

    def p8(p):
        detail = {a: by[(p, a)]['residency']['npu_active_share'] for a in pipeline_arms}
        ok = (detail['A0'] >= 0.95 and detail['B1000'] <= detail['A0'] - 0.05
              and detail['C1000'] <= detail['A0'] - 0.05)
        return ok, detail

    for name, fn in (('P1_integrity', p1), ('P2_latency', p2), ('P3_evaluator_wakeups', p3),
                     ('P4_sai_dma_manipulation_check', p4), ('P5_a72_busy_share_unchanged', p5),
                     ('P6_a72_cpu_sleep_share_unchanged', p6), ('P7_a72_idle_entries_fall', p7),
                     ('P8_npu_runtime_pm', p8)):
        per_pass(name, fn)
    out.update(evaluate_w(w_summaries))
    return out


def w1_check(summary):
    """W1: the fraction of calls that found the NPU suspended never falls as
    the gap grows, and is 0 at gap 0 and 1 at the longest gap."""
    gaps = sorted(summary['per_gap'], key=int)
    frac = [summary['per_gap'][g]['suspended_before'] / summary['per_gap'][g]['n'] for g in gaps]
    mono = all(b >= a for a, b in zip(frac, frac[1:]))
    return mono and frac[0] == 0 and frac[-1] == 1, {'suspended_fraction_by_gap_ms': dict(zip(gaps, frac))}


def w2_check(trials):
    """W2: calls that found the NPU suspended take longer at the median than
    calls that found it active (pooled over gaps)."""
    sus = sorted(t['inference_us'] for t in trials if t['before']['status'] == 'suspended')
    act = sorted(t['inference_us'] for t in trials if t['before']['status'] == 'active')
    ms, ma = (percentile(sus, 50) if sus else None), (percentile(act, 50) if act else None)
    return bool(sus and act and ms > ma), {'median_us_suspended_before': ms, 'median_us_active_before': ma,
                                           'n_suspended': len(sus), 'n_active': len(act)}


def evaluate_w(w_summaries):
    """W1 and W2 per invocation; PASS only if each holds in every invocation
    (and at least one ran)."""
    w1 = {name: guarded(w1_check, summary) for name, (summary, _) in w_summaries.items()}
    w2 = {name: guarded(w2_check, trials) for name, (_, trials) in w_summaries.items()}
    return {key: {'per_invocation': res, 'result': overall(res)}
            for key, res in (('W1_suspend_threshold', w1), ('W2_resume_cost', w2))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    root = Path(a.runs)
    runs = []
    for line in (root / 'schedule.txt').read_text().splitlines():
        ps, arm = line.split()
        d = root / f'p{ps}_{arm}'
        r = idle_run(d) if arm == 'I0' else pipeline_run(d, arm)
        runs.append({'pass': int(ps), 'order': len(runs), **r})
    w = {}
    for name in ('w1', 'w2'):
        if (root / name / 'summary.json').exists():
            w[name] = (json.loads((root / name / 'summary.json').read_text()), jsonl(root / name / 'trials.jsonl'))
    report = {'runs': runs, 'w': {k: v[0] for k, v in w.items()}, 'predictions': evaluate(runs, w),
              'labels': {'residency': 'OS-reported counters (cpuidle, cpufreq, devfreq, runtime PM, interrupts), '
                                      'not power; energy NOT measured in Stage 6',
                         'latency_ms.sample_to_decision': 't_decision - capture instant of the window end sample '
                                                          '(driver hw_pos/t_hw pair)'}}
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    for r in runs:
        res = r['residency']
        a72 = res['clusters']['a72']
        line = (f"p{r['pass']} {r['arm']:<6} a72 cpu-sleep {a72['state_share_mean'].get('cpu-sleep', 0):.4f} "
                f"busy {a72['busy_share_mean']:.4f} entries/s {a72['idle_entries_per_s']:.0f} "
                f"npu active {res['npu_active_share']} intr/s {res['irq']['total_per_s']:.0f}")
        if r['arm'] != 'I0':
            lat = r['latency_ms']['sample_to_decision']
            line += (f" | L_sd med {lat['median']:.1f} p99 {lat['p99']:.1f} max {lat['max']:.1f} ms"
                     f" | eval ctxt/s {r['evaluator_voluntary_ctxt_per_s']:.1f}"
                     f" | loss_free {r['integrity']['loss_free']}")
        print(line)
    print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))


if __name__ == '__main__':
    main()
