#!/usr/bin/env python3
"""Consolidated ROCK 4D baseline analysis (issue #107): latency, throughput,
power, energy per inference and accuracy from one session, under the committed
configuration configs/baseline-rock4d.json.

Inputs, all under one evidence directory:
  <evid>/<tag>_offsets.json     host-board clock offsets bracketing each arm
                                (scripts/host_board_clock_offset.py)
  <evid>/board/<tag>/arm.json   the arm's record (scripts/baseline_load.py)
  <evid>/board/<tag>/calls.jsonl  one row per inference (load arms)
  <evid>/board/golden_<arm><suffix>/rknn_summary.json   scripts/benchmark.py
  <evid>/board/vendor_<arm>.log   the unmodified vendor rknn_benchmark
  <evid>/board/versions.json    software versions
plus one continuous scripts/fnb58_logger.py capture. <tag> is p<pass>_<arm>.

Rules:
- A load window is bounded by two of the board's own post-call timestamps: it
  opens at the first stamp at least settle_s after the loop start and closes at
  the last stamp at most window_s later. The inferences in it are counted, not
  estimated. An idle window is [start + settle_s, start + settle_s + window_s]
  of a sleeping process. No ssh reaches the board inside a window.
- Board stamps are CLOCK_MONOTONIC, mapped to board wall time by the anchor
  pair taken at loop start, then to host time by the median measured offset.
- Power, coverage, gaps, CRC and the per-window uncertainty
  2*u_offset/T + gap fraction + CRC-bad fraction are #56's registered rules,
  reused from scripts/fnb58_energy_analyze.py, constants included.
- Energy per inference, whole-device = mean power x window length / inferences.
  Above idle = (load - same-pass idle) x window length / inferences, with the
  difference's resolution max(u_a + u_b, u_repeat), u_repeat being the largest
  same-arm pass-to-pass power difference (#60's floor rule).
- Latency is synchronous call wall time, never accelerator execution time.
- Power is boundary 3, whole-device at the board DC input as wired.

  cfg KEY [--config C]          print one configuration value (dotted key)
  schedule [--config C]         print the registered window specs
  report --evid E --log L --out SUMMARY.json [--config C]

`cfg` and `schedule` are stdlib-only (the bench host runs them bare); `report`
also needs NumPy and runs in the pinned container.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import fnb58_energy_analyze as fea

CONFIG = 'configs/baseline-rock4d.json'
ARM_JSON, CALLS = 'arm.json', 'calls.jsonl'
STAGES = ('preprocess_us', 'inference_us', 'postprocess_us', 'total_us')
SUMMARY_SCHEMA = 'baseline-summary-1.0'
VENDOR_AVG = re.compile(r'Avg Time ([\d.]+)ms, Avg FPS = ([\d.]+)')
VENDOR_VERSION = re.compile(r'rknnrt version: (\S+) \(([^)]*)\), driver version: (\S+)')
NS = 1_000_000_000


# --- configuration (stdlib) --------------------------------------------------

def load_config(path=CONFIG):
    return json.loads(Path(path).read_text())


def cfg_get(cfg, dotted):
    """A dotted key, or one of the DERIVED values the shell drivers need."""
    if dotted in DERIVED:
        return DERIVED[dotted](cfg)
    node = cfg
    for part in dotted.split('.'):
        node = node[part]
    return node


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_spec(spec):
    """'<pass>:<arm>' -> (pass, arm)."""
    p, sep, arm = spec.partition(':')
    if not sep or not p or not arm or ':' in arm:
        raise ValueError(f'bad spec {spec!r}: need <pass>:<arm>')
    return p, arm


def tag(p, arm):
    return f'p{p}_{arm}'


def arm_seconds(cfg):
    """How long every arm runs: the window plus its settle and tail."""
    w = cfg['window']
    return w['settle_s'] + w['window_s'] + w['tail_s']


DERIVED = {
    'arm_seconds': arm_seconds,
    'load_arms': lambda c: ' '.join(k for k, v in c['arms'].items() if v['kind'] == 'load'),
    # '-' stands for the empty suffix, which a shell word list cannot carry
    'golden_suffixes': lambda c: ' '.join(s or '-' for s in c['golden']['invocations']),
}


def check_schedule(cfg):
    """Every spec names a configured arm, no (pass, arm) repeats, and every
    arm appears once per pass: the report pairs each load window with its own
    pass's idle window."""
    seen = set()
    for spec in cfg['schedule']:
        p, arm = parse_spec(spec)
        if arm not in cfg['arms']:
            raise ValueError(f'schedule names unknown arm {arm!r}')
        if (p, arm) in seen:
            raise ValueError(f'schedule repeats {spec!r}')
        seen.add((p, arm))
    for p in {p for p, _ in seen}:
        missing = set(cfg['arms']) - {a for q, a in seen if q == p}
        if missing:
            raise ValueError(f'pass {p} lacks arms {sorted(missing)}')
    return [parse_spec(s) for s in cfg['schedule']]


# --- statistics (pure, stdlib) ----------------------------------------------

def percentile(ordered, q):
    """Linear-interpolation percentile of an ascending list (numpy's default)."""
    if not ordered:
        raise ValueError('percentile of no samples')
    k = (len(ordered) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize_us(values):
    s = sorted(values)
    return {'n': len(s), 'median_us': percentile(s, 50), 'p90_us': percentile(s, 90),
            'p95_us': percentile(s, 95), 'p99_us': percentile(s, 99),
            'min_us': s[0], 'max_us': s[-1], 'mean_us': sum(s) / len(s)}


# --- window selection (pure) -------------------------------------------------

def wall_ns(anchor, perf_ns):
    """A CLOCK_MONOTONIC stamp as board wall time, through one anchor pair."""
    return anchor['wall_ns'] + (perf_ns - anchor['perf_ns'])


def anchor_disagreement_s(span):
    """How far the wall clock and the monotonic clock drifted apart over the
    arm (an NTP step would show here and would misplace the window)."""
    wall = span['end']['wall_ns'] - span['start']['wall_ns']
    perf = span['end']['perf_ns'] - span['start']['perf_ns']
    return abs(wall - perf) / NS


def idle_window(span, settle_s, window_s):
    """(t0, t1) in monotonic ns, or None when the arm ended too early."""
    t0 = span['start']['perf_ns'] + int(settle_s * NS)
    t1 = t0 + int(window_s * NS)
    return (t0, t1) if t1 <= span['end']['perf_ns'] else None


def load_window(span, calls, settle_s, window_s):
    """(t0, t1, in-window calls) bounded by post-call stamps, or None.

    t0 is the first stamp at least settle_s after the loop start; t1 the last
    stamp at most window_s after t0. The calls with t0 < t_end_ns <= t1 ran
    wholly between the two stamps, so their count is exact."""
    earliest = span['start']['perf_ns'] + int(settle_s * NS)
    stamps = [c['t_end_ns'] for c in calls]
    opening = next((t for t in stamps if t >= earliest), None)
    if opening is None:
        return None
    limit = opening + int(window_s * NS)
    inside = [c for c in calls if opening < c['t_end_ns'] <= limit]
    if not inside:
        return None
    return opening, inside[-1]['t_end_ns'], inside


def first_top1(calls, images):
    """Per corpus image: the top-1 of its first call, and whether every later
    call of it agreed. An image never called is None."""
    first, stable = [None] * images, [True] * images
    for c in calls:
        i = c['index']
        if first[i] is None:
            first[i] = c['top1']
        elif c['top1'] != first[i]:
            stable[i] = False
    return first, stable


# --- one window --------------------------------------------------------------

def read_arm(arm_dir):
    arm_dir = Path(arm_dir)
    path = arm_dir / ARM_JSON
    if not path.exists():
        return None, []
    arm = json.loads(path.read_text())
    calls_path = arm_dir / CALLS
    calls = ([json.loads(l) for l in calls_path.read_text().splitlines() if l.strip()]
             if calls_path.exists() else [])
    return arm, calls


def expected_artifacts(cfg, arm_name):
    """The SHA256s the configuration pins for this arm's record."""
    exp = {'librknnrt_sha256': None, 'model_sha256': None, 'inputs_sha256': None}
    spec = cfg['arms'][arm_name]
    if spec['kind'] == 'load':
        exp = {'librknnrt_sha256': cfg['runtime']['librknnrt_sha256'],
               'model_sha256': spec['model_sha256'],
               'inputs_sha256': cfg['corpus']['inputs_sha256']}
    return exp


def window(cfg, p, arm_name, arm, calls, offsets, packets, capture_meta, config_sha):
    """One window's record. A missing or malformed arm is an invalid window,
    reported as such, never a crash."""
    w, v = cfg['window'], cfg['validity']
    kind = cfg['arms'][arm_name]['kind']
    off = fea.resolve_offset(offsets)
    rec = arm or {}                      # a missing arm reads as empty fields
    pre, post = rec.get('pre') or {}, rec.get('post') or {}
    out = {'tag': tag(p, arm_name), 'pass': p, 'arm': arm_name, 'kind': kind, 'offset': off}
    sel = None
    if arm and arm.get('span'):
        sel = (idle_window(arm['span'], w['settle_s'], w['window_s']) if kind == 'idle'
               else load_window(arm['span'], calls, w['settle_s'], w['window_s']))
    inside = sel[2] if sel and kind == 'load' else []
    T = (sel[1] - sel[0]) / NS if sel else 0.0
    integ = None
    if sel and off['offset_s'] is not None:
        shift = int(off['offset_s'] * NS)
        t0 = wall_ns(arm['span']['start'], sel[0]) - shift
        t1 = wall_ns(arm['span']['start'], sel[1]) - shift
        integ = fea.integrate(packets, t0, t1)
        out.update({'host_t0_ns': t0, 'host_t1_ns': t1})
    covered = integ['covered_s'] if integ else 0.0
    coverage = covered / T if T > 0 else 0.0
    n_packets = (integ['packets'] + integ['crc_bad_packets']) if integ else 0
    crc_frac = integ['crc_bad_packets'] / n_packets if n_packets else 1.0
    mean_w = integ['energy_j'] / covered if covered else None
    rel_u = ((2 * off['uncertainty_s']) / T + (1 - coverage) + crc_frac
             if T > 0 and off['uncertainty_s'] is not None else None)

    exp = expected_artifacts(cfg, arm_name)
    lib = rec.get('runtime_library') or {}
    checks = {
        'arm_complete': bool(arm and arm.get('complete')),
        'window_selected': sel is not None,
        'window_length_ok': w['window_s'] - v['window_length_slack_s'] <= T <= w['window_s'],
        'clock_anchor_ok': bool(arm and arm.get('span') and anchor_disagreement_s(arm['span'])
                                <= v['max_clock_anchor_disagreement_s']),
        'git_clean': bool(arm) and arm.get('git_dirty') is False and bool(arm.get('git_commit')),
        'config_matches': bool(arm) and arm.get('config_sha256') == config_sha,
        'no_foreign_processes': bool(arm) and arm.get('foreign_pre') == [] and arm.get('foreign_post') == [],
        'artifacts_match': bool(arm) and (kind == 'idle' or (
            arm.get('model_sha256') == exp['model_sha256']
            and arm.get('inputs_sha256') == exp['inputs_sha256']
            and lib.get('sha256') == exp['librknnrt_sha256'])),
        'stop_record_present': 'stop' in capture_meta,
        'coverage_ok': coverage >= fea.MIN_COVERAGE,
        'crc_ok': crc_frac <= fea.MAX_CRC_BAD_FRAC,
        'offset_unc_ok': off['uncertainty_s'] is not None and off['uncertainty_s'] <= fea.MAX_OFFSET_UNC_S,
        'offset_spread_ok': off['spread_s'] is not None and off['spread_s'] <= fea.MAX_OFFSET_SPREAD_S,
        'offset_both_probes_ok': off['n'] >= v['min_offset_probes'],
        'rail_ok': bool(integ and integ['v_ge_frac'] is not None
                        and integ['v_ge_frac'] >= fea.RAIL_MIN_FRAC),
    }
    if kind == 'load':
        checks['inferences_counted'] = len(inside) > 0
    out.update({
        'window_s': T, 'coverage': coverage, 'crc_bad_fraction': crc_frac,
        'mean_power_w': mean_w, 'rel_uncertainty': rel_u,
        'u_w': mean_w * rel_u if mean_w is not None and rel_u is not None else None,
        'energy_j': mean_w * T if mean_w is not None else None,
        'v_min': integ['v_min'] if integ else None,
        'v_ge_frac': integ['v_ge_frac'] if integ else None,
        'samples': integ['samples'] if integ else 0,
        'boot_id': rec.get('boot_id'), 'git_commit': rec.get('git_commit'),
        'thermal_mc_pre': pre.get('thermal_mc'),
        'thermal_mc_post': post.get('thermal_mc'),
        'cpufreq_pre': pre.get('cpufreq'),
        'devfreq_hz_pre': pre.get('devfreq_hz'),
        'devfreq_hz_post': post.get('devfreq_hz'),
        'loadavg_pre': rec.get('loadavg_pre')})
    if kind == 'load':
        n = len(inside)
        out.update({
            'inferences': n, 'calls_in_arm': len(calls),
            '_inference_us': [c['inference_us'] for c in inside],   # pooled by the report, then dropped
            'throughput_ips': n / T if T > 0 else None,
            'latency': {s: summarize_us([c[s] for c in inside]) for s in STAGES} if n else None,
            'energy_per_inference_j': mean_w * T / n if mean_w is not None and n else None,
            'u_energy_per_inference_j': (mean_w * rel_u * T / n
                                         if mean_w is not None and rel_u is not None and n else None),
            'cpus_allowed': rec.get('cpus_allowed'),
            'memory_footprint': rec.get('memory_footprint')})
    out['integrity'] = {**checks, 'valid': all(checks.values())}
    return out


# --- the report --------------------------------------------------------------

def repeat_floor(windows):
    """u_repeat: the largest same-arm pass-to-pass mean-power difference over
    arms with at least two valid windows; None when no arm has two."""
    diffs = {}
    for arm in sorted({w['arm'] for w in windows}):
        ps = [w['mean_power_w'] for w in windows if w['arm'] == arm and w['integrity']['valid']]
        if len(ps) >= 2:
            diffs[arm] = max(ps) - min(ps)
    return (max(diffs.values()) if diffs else None), diffs


def increment(load, idle, u_repeat):
    """Load minus same-pass idle, with #60's floor. Undecidable (an invalid
    window, or no repeatability floor) is unresolved, never a pass by default."""
    if (not load or not idle or not load['integrity']['valid'] or not idle['integrity']['valid']
            or u_repeat is None):
        return {'delta_w': None, 'floor_w': None, 'resolved': False}
    d = load['mean_power_w'] - idle['mean_power_w']
    budget = load['u_w'] + idle['u_w']
    floor = max(budget, u_repeat)
    n, T = load['inferences'], load['window_s']
    return {'delta_w': d, 'budget_w': budget, 'u_repeat_w': u_repeat, 'floor_w': floor,
            # Directional: the claim is that load EXCEEDS idle. A load window below
            # idle is never "resolved", however large the gap.
            'resolved': d > floor,
            'energy_per_inference_above_idle_j': d * T / n,
            'u_energy_per_inference_above_idle_j': floor * T / n}


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def arm_summary(cfg, arm_name, windows, increments):
    ws = [w for w in windows if w['arm'] == arm_name]
    valid = [w for w in ws if w['integrity']['valid']]
    # Every figure below comes from valid windows only: an invalid window is
    # listed, counted in `windows`, and contributes nothing.
    out = {'windows': [w['tag'] for w in ws], 'valid_windows': len(valid),
           'all_windows_valid': bool(ws) and len(valid) == len(ws),
           'mean_power_w': mean_or_none([w['mean_power_w'] for w in valid]),
           'mean_power_w_by_pass': {w['pass']: w['mean_power_w'] for w in valid},
           'u_w_by_pass': {w['pass']: w['u_w'] for w in valid}}
    if cfg['arms'][arm_name]['kind'] != 'load':
        return out
    incs = [increments[w['tag']] for w in valid]
    pooled = sorted(us for w in valid for us in w.pop('_inference_us'))
    out.update({
        'inferences': sum(w['inferences'] for w in valid),
        'throughput_ips': mean_or_none([w['throughput_ips'] for w in valid]),
        'throughput_ips_by_pass': {w['pass']: w['throughput_ips'] for w in valid},
        'inference_latency_pooled': summarize_us(pooled) if pooled else None,
        'inference_median_us_by_pass': {w['pass']: w['latency']['inference_us']['median_us']
                                        for w in valid},
        'energy_per_inference_j': mean_or_none([w['energy_per_inference_j'] for w in valid]),
        'energy_per_inference_j_by_pass': {w['pass']: w['energy_per_inference_j'] for w in valid},
        'above_idle_w': mean_or_none([i['delta_w'] for i in incs]),
        'above_idle_resolved_every_pass': bool(incs) and all(i['resolved'] for i in incs),
        'energy_per_inference_above_idle_j': mean_or_none(
            [i.get('energy_per_inference_above_idle_j') for i in incs]),
        'u_energy_per_inference_above_idle_j': max(
            (i['u_energy_per_inference_above_idle_j'] for i in incs
             if i.get('u_energy_per_inference_above_idle_j') is not None), default=None)})
    return out


def accuracy_block(cfg, arm_calls, labels, host_top1):
    """Top-1 per load arm from each image's first call across the session's
    passes in schedule order, against the labels and the host fp32 reference."""
    from corpus_eval import accuracy, mcnemar_exact, paired
    images = cfg['corpus']['images']
    out, tops = {}, {}
    for arm_name, calls in arm_calls.items():
        first, stable = first_top1(calls, images)
        if None in first:
            out[arm_name] = {'evaluated': False,
                             'note': f'{first.count(None)} of {images} images never called'}
            continue
        tops[arm_name] = first
        out[arm_name] = {'evaluated': True, 'calls': len(calls),
                         'top1': accuracy(labels, first),
                         'images_stable_across_calls': sum(stable),
                         'vs_host_fp32': paired(labels, host_top1, first)}
    out['host_fp32'] = {'top1': accuracy(labels, host_top1)}
    if 'fp16' in tops and 'i8' in tops:
        b = sum(1 for f, q, y in zip(tops['fp16'], tops['i8'], labels) if f == y and q != y)
        c = sum(1 for f, q, y in zip(tops['fp16'], tops['i8'], labels) if f != y and q == y)
        out['fp16_vs_i8'] = {'fp16_only_correct': b, 'i8_only_correct': c,
                             'mcnemar_exact_p': mcnemar_exact(b, c)}
    return out


def golden_block(cfg, board):
    """scripts/benchmark.py summaries, as written: run medians and the
    per-run percentiles of the registered default protocol."""
    out = {}
    for arm_name, spec in cfg['arms'].items():
        if spec['kind'] != 'load':
            continue
        for suffix in cfg['golden']['invocations']:
            name = f'golden_{arm_name}{suffix}'
            path = Path(board) / name / 'rknn_summary.json'
            if not path.exists():
                out[name] = {'present': False}
                continue
            s = json.loads(path.read_text())
            out[name] = {'present': True, 'all_correct': s['all_correct'],
                         'model_sha256': s['model_sha256'], 'git_commit': s['git_commit'],
                         'git_dirty': s['git_dirty'],
                         'warmup': s['warmup'], 'iterations': s['iterations'], 'repeats': s['repeats'],
                         'atol': s['atol'], 'rtol': s['rtol'],
                         'run_inference_median_us': s['run_inference_median_us'],
                         'run_inference_p90_us': [r['stages']['inference_us']['p90_us'] for r in s['run_reports']],
                         'run_inference_p99_us': [r['stages']['inference_us']['p99_us'] for r in s['run_reports']],
                         'peak_rss_kib': s['memory_footprint']['peak_rss_kib']}
    return out


def vendor_block(cfg, board):
    out = {}
    for arm_name, spec in cfg['arms'].items():
        if spec['kind'] != 'load':
            continue
        path = Path(board) / f'vendor_{arm_name}.log'
        text = path.read_text() if path.exists() else ''
        avg, ver = VENDOR_AVG.search(text), VENDOR_VERSION.search(text)
        out[arm_name] = {'present': bool(avg),
                         'avg_ms': float(avg.group(1)) if avg else None,
                         'avg_fps': float(avg.group(2)) if avg else None,
                         'rknnrt_version': ver.group(1) if ver else None,
                         'rknnrt_build': ver.group(2) if ver else None,
                         'driver_version': ver.group(3) if ver else None}
    return out


def predictions(cfg, windows, arms, acc):
    """The registered rules (configs/baseline-rock4d.json `predictions`).
    Missing evidence is a FAIL: an absent window demonstrates nothing."""
    pr = cfg['predictions']
    res = {}

    def put(key, rule, value, ok):
        res[key] = {'rule': rule, 'value': value, 'result': 'PASS' if ok else 'FAIL'}

    # A prediction about an arm is decided only when every scheduled window of
    # that arm is valid; a figure resting on a partial arm is a FAIL.
    idle = arms.get('idle', {}).get('mean_power_w')
    idle_ok = arms.get('idle', {}).get('all_windows_valid', False)
    lo, hi = pr['p1_idle_power_w']
    put('P1_idle_in_band', f'{lo} W <= idle mean power <= {hi} W', idle,
        idle_ok and idle is not None and lo <= idle <= hi)
    loads = [a for a, s in cfg['arms'].items() if s['kind'] == 'load']
    loads_ok = idle_ok and all(arms[a]['all_windows_valid'] for a in loads)
    put('P2_load_resolved', 'every load window exceeds its same-pass idle window by more than '
        'max(u_a + u_b, u_repeat)',
        {a: arms[a].get('above_idle_w') for a in loads},
        loads_ok and all(arms[a].get('above_idle_resolved_every_pass') for a in loads))
    fp16 = acc.get('fp16', {})
    fp16_ok = arms.get('fp16', {}).get('all_windows_valid', False)
    agree = fp16.get('vs_host_fp32', {}).get('top1_agreement', {}).get('rate')
    put('P3_fp16_matches_host', f'board fp16 top-1 == host fp32 top-1 on >= {pr["p3_min_fp16_host_agreement"]:.0%}',
        agree, fp16_ok and agree is not None and agree >= pr['p3_min_fp16_host_agreement'])
    rate, host = fp16.get('top1', {}).get('rate'), acc['host_fp32']['top1']['rate']
    delta = None if rate is None else abs(rate - host)
    put('P4_fp16_accuracy_tracks_host', f'|board fp16 accuracy - host fp32 accuracy| <= {pr["p4_max_accuracy_delta"]}',
        delta, fp16_ok and delta is not None and delta <= pr['p4_max_accuracy_delta'])
    by_pass = {a: arms[a].get('throughput_ips_by_pass', {}) for a in ('fp16', 'i8')}
    faster = [by_pass['i8'].get(p) is not None and by_pass['fp16'].get(p) is not None
              and by_pass['i8'][p] > by_pass['fp16'][p] for p in by_pass['fp16']]
    put('P5_int8_faster', 'int8 throughput exceeds fp16 throughput in every pass', by_pass,
        loads_ok and bool(faster) and all(faster))
    e = {a: arms[a].get('energy_per_inference_j') for a in ('fp16', 'i8')}
    put('P6_int8_cheaper', 'int8 whole-device energy per inference is below fp16\'s', e,
        loads_ok and None not in e.values() and e['i8'] < e['fp16'])
    put('P7_sampling_health', f'every window: coverage >= {fea.MIN_COVERAGE:.0%}, CRC-bad <= '
        f'{fea.MAX_CRC_BAD_FRAC:.1%}, >= {fea.RAIL_MIN_FRAC:.0%} of samples >= {fea.RAIL_MIN_V} V',
        {w['tag']: [w['coverage'], w['crc_bad_fraction'], w['v_ge_frac']] for w in windows},
        all(w['integrity']['coverage_ok'] and w['integrity']['crc_ok'] and w['integrity']['rail_ok']
            for w in windows))
    res['all_pass'] = all(r['result'] == 'PASS' for r in res.values())
    return res


COVERAGE = {
    'inference_latency': 'observed: synchronous call wall time (copy -> RKNNLite call -> argmax), '
                         'time.perf_counter_ns; NOT accelerator execution time',
    'throughput': 'observed: inferences counted between two board timestamps / their distance; '
                  'closed loop, one stream, one process, Python submission path',
    'power': 'observed at boundary 3: whole-device at the board DC input as wired, '
             'host-integrated from FNB58 samples',
    'energy_per_inference_whole_device': 'derived: window mean power x window length / counted inferences; '
                                         'includes the idle floor and every peripheral',
    'energy_per_inference_above_idle': 'derived: (load - same-pass idle) x window length / counted inferences; '
                                       'a whole-device difference, NOT NPU energy',
    'accuracy': 'observed: top-1 on the fixed 1000-image ImageNetV2 matched-frequency subset; '
                'NOT ImageNet validation accuracy',
    'software_versions': 'observed on the board at session end',
    'vendor_control': 'observed: unmodified rknn_benchmark average call time, no Python in the path',
    'npu_execution_time': 'NOT measured',
    'inference_only_energy_boundary_1': 'NOT measured',
    'per_rail_energy_boundary_2': 'NOT measured (the board has no rail current sensing)',
    'npu_core_mask_accepted': 'NOT measured (requested mask recorded; the runtime does not report it)',
    'instrument_absolute_calibration': 'NOT characterized (manufacturer specification only)',
    'thermal_steady_state': 'NOT established; zone temperatures recorded before and after each arm',
    'ambient_temperature': 'NOT measured',
    'governors': 'uncontrolled, recorded before and after each arm',
    'batching_multistream_offline': 'NOT measured',
}


def report(a):
    import numpy as np
    from benchmark import git_provenance, resolved_packages
    cfg = load_config(a.config)
    schedule = check_schedule(cfg)
    config_sha = sha256_file(a.config)
    evid = Path(a.evid)
    board = evid / 'board'
    packets, capture_meta = fea.load_packets(a.log)

    windows, arm_calls = [], {}
    for p, arm_name in schedule:
        t = tag(p, arm_name)
        arm, calls = read_arm(board / t)
        opath = evid / f'{t}_offsets.json'
        offsets = json.loads(opath.read_text()) if opath.exists() else []
        w = window(cfg, p, arm_name, arm, calls, offsets, packets, capture_meta, config_sha)
        if w['kind'] == 'load' and w['integrity']['valid']:
            arm_calls.setdefault(arm_name, []).extend(calls)
        windows.append(w)

    u_repeat, pass_diffs = repeat_floor(windows)
    by_tag = {w['tag']: w for w in windows}
    increments = {w['tag']: increment(w, by_tag.get(tag(w['pass'], 'idle')), u_repeat)
                  for w in windows if w['kind'] == 'load'}
    arms = {name: arm_summary(cfg, name, windows, increments) for name in cfg['arms']}
    for w in windows:
        w.pop('_inference_us', None)

    with open(cfg['corpus']['labels_csv'], newline='') as f:
        labels = [int(r['class']) for r in csv.DictReader(f)]
    host_logits = np.load(cfg['corpus']['host_logits'], allow_pickle=False)
    host_top1 = [int(np.argmax(v)) for v in host_logits]
    acc = accuracy_block(cfg, arm_calls, labels, host_top1)

    vpath = board / 'versions.json'
    boots = {w['boot_id'] for w in windows}
    commits = {w['git_commit'] for w in windows}
    session = {'one_boot': len(boots) == 1 and None not in boots, 'boot_ids': sorted(b or 'missing' for b in boots),
               'one_commit': len(commits) == 1 and None not in commits,
               'git_commits': sorted(c or 'missing' for c in commits),
               'all_windows_valid': all(w['integrity']['valid'] for w in windows)}
    preds = predictions(cfg, windows, arms, acc)
    golden, vendor = golden_block(cfg, board), vendor_block(cfg, board)
    out = {'schema': SUMMARY_SCHEMA, 'issue': cfg['issue'],
           'config': {'path': a.config, 'sha256': config_sha, 'content': cfg},
           'analyzer': {'utc': datetime.now(timezone.utc).isoformat(),
                        'script_sha256': sha256_file(__file__),
                        'energy_rules_sha256': sha256_file(fea.__file__),
                        **git_provenance(),
                        'container_image': os.environ.get('CONTAINER_IMAGE'),
                        'container_image_id': os.environ.get('CONTAINER_IMAGE_ID') or None,
                        'python': platform.python_version(), 'numpy_version': np.__version__,
                        'resolved_packages': resolved_packages()},
           'corpus_sha256': {'labels_csv': sha256_file(cfg['corpus']['labels_csv']),
                             'host_logits': sha256_file(cfg['corpus']['host_logits'])},
           'capture': {'start': capture_meta.get('start'), 'stop': capture_meta.get('stop')},
           'session': session, 'arms': arms, 'accuracy': acc,
           'power_repeatability': {'u_repeat_w': u_repeat, 'pass_difference_w_by_arm': pass_diffs},
           'increments': increments, 'windows': windows,
           'golden': golden, 'vendor_control': vendor,
           'versions': json.loads(vpath.read_text()) if vpath.exists() else None,
           'predictions': preds,
           'baseline_complete': bool(session['all_windows_valid'] and session['one_boot']
                                     and session['one_commit'] and vpath.exists()
                                     and all(g['present'] for g in golden.values())
                                     and all(v['present'] for v in vendor.values())),
           'coverage': COVERAGE,
           'uncertainty_notes': [
               'Per-window power uncertainty is 2*u_offset/T + gap fraction + CRC-bad fraction (#56).',
               'A power difference is resolved only beyond max(u_a + u_b, u_repeat) (#60).',
               'The inference count is exact; the window length is one monotonic clock difference.',
               'Latency percentiles are descriptive; no confidence interval is claimed for them.',
               'Accuracy carries a Wilson 95% interval over 1000 images.',
               'Meter accuracy is the manufacturer specification, not independently characterized.']}
    Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({'baseline_complete': out['baseline_complete'], 'session': session,
                      'u_repeat_w': u_repeat,
                      'arms': {k: {f: v.get(f) for f in ('mean_power_w', 'throughput_ips',
                                                         'energy_per_inference_j',
                                                         'energy_per_inference_above_idle_j')}
                               for k, v in arms.items()},
                      'accuracy': {k: v['top1']['rate'] for k, v in acc.items()
                                   if isinstance(v, dict) and 'top1' in v},
                      'predictions': {k: v['result'] for k, v in preds.items() if k != 'all_pass'}},
                     indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    cp = sub.add_parser('cfg')
    cp.add_argument('key')
    sp = sub.add_parser('schedule')
    rp = sub.add_parser('report')
    for flag in ('--evid', '--log', '--out'):
        rp.add_argument(flag, required=True)
    for parser in (cp, sp, rp):
        parser.add_argument('--config', default=CONFIG)
    a = p.parse_args()
    if a.cmd == 'cfg':
        v = cfg_get(load_config(a.config), a.key)
        print(v if isinstance(v, (str, int, float)) else json.dumps(v))
    elif a.cmd == 'schedule':
        cfg = load_config(a.config)
        check_schedule(cfg)
        print(' '.join(cfg['schedule']))
    else:
        report(a)


if __name__ == '__main__':
    main()
