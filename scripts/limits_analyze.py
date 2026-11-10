#!/usr/bin/env python3
"""Issue #104: how much of one inference call is limited by compute, memory,
synchronization and data movement? (docs/preregistration-limits.md)

The method manipulates clocks per phase; it adds no counter. scripts/
rknn_phase_probe.c times each call's phases on the host clock (t_set, t_run,
t_get) and reads the DRIVER-REPORTED run_duration. scripts/limits_board.sh pins
the NPU devfreq, the DDR devfreq (dmc) and the A72 policy (min = max) per clock
cell, and runs the probe once per (workload, I/O mode, perf flag, variant) in
each cell.

Definitions (each one is a manipulation, not a label):
  compute          component of run_duration that scales with 950 / f_NPU
  memory           component of run_duration that scales with 2736 / f_DDR
  synchronization  t_run - run_duration (per call), plus the near-empty anchor's
                   fixed intercept; its sensitivity to A72 2208 vs 1008 MHz
  data movement    t_set + t_get; normal minus zero-copy I/O
Fit per workload and phase on cell medians: t = a + b*(950/f_NPU) + c*(2736/f_DDR),
plus an interaction term d*(950/f_NPU)*(2736/f_DDR) to test the additive model.
Shares at the reference point (NPU 950 / DDR 2736 / A72 2208 MHz) with
bootstrap CIs over runs (each run = 200 measured calls).

run_duration is driver-reported, never measured accelerator time. Stdlib only,
so it runs on the host over pulled board results.

  schedule --seed N [--ddr-534]      the registered invocation order (board script input)
  workload-args NAME                 the probe arguments for one workload
  summarize DIR                      descriptive per-invocation medians (smoke / status; NOT the analysis)
  analyze --runs DIR --out FILE      the report
"""
import argparse
import json
import math
import random
from pathlib import Path

from recompute_summary import percentile
from resnet50_bimodality_analyze import guarded, jsonl, overall

# --- constants: issue #104's design. They become registered only when
# docs/preregistration-limits.md (#104 Phase 2, merged before any measured run) fixes
# them; that document, not this file, is the record of what was fixed in advance.
NPU_MHZ = (300, 500, 700, 950)
DDR_MHZ = (1320, 1968, 2736)
DDR_OPTIONAL_MHZ = 534          # in the grid only if the smoke showed the pin holds (prereg decides)
REF_NPU, REF_DDR, REF_CPU = 950, 2736, 2208
CPU_LOW_MHZ = 1008              # the one A72 sensitivity cell, at the reference NPU/DDR corner
A72_CPUS = [4, 5, 6, 7]
A53_CPUS = [0, 1, 2, 3]         # Q2 submitter, as #20 (STREAM on the A72 cluster)
PROTOCOL = (30, 200, 3)         # warm-up, iterations, repeats per invocation
PASSES = (1, 2)
BOOTSTRAP = 2000
BOOT_SEED = 104

M1_MIN_RATIO = 2.5              # compute anchor run_duration(300) / run_duration(950) at DDR 2736 (ideal 3.17)
M2_MIN_RATIO = 1.4              # memory anchor run_duration(1320) / run_duration(2736) at NPU 950 (ideal 2.07)
M3_MAX_SPREAD = 0.10            # sync anchor t_run - run_duration: max / min - 1 over all NPU x DDR cells
M4_MIN_REMOVED = 0.80           # datamove anchor: 1 - (t_set+t_get)_zerocopy / (t_set+t_get)_normal at the reference
INTERACTION_MIN_SHARE = 0.05    # |d| / fitted t at the reference: an interaction smaller than this is not practical
PERTURB_MAX = 0.05              # COLLECT_PERF on/off: |t_run(on) / t_run(off) - 1| above this (CI excluding 1) flags it
LOCALIZE_SPLIT = 0.5            # Q1/Q2: device share of an effect above / below this, CI-wise
DOMINANT_SHARE = 0.5            # P1/P2: host (or device) share of the reference call, CI-wise
P1_HOST_DOMINATED = ('tiny_cnn', 'kws')
P2_DEVICE_DOMINATED = ('resnet50', 'mnv2_fp16')

ANCHORS = ('sync', 'compute', 'memory', 'datamove')
# Real workloads: the existing measured artifacts and their registered contracts.
# tiny_cnn uses benchmark.RKNN_DEFAULT_ATOL/RTOL (asserted equal by the unit tests).
WORKLOADS = {
    **{a: {'model': f'artifacts/limits_{a}_rk3576.rknn', 'input': f'artifacts/limits_{a}_input.npy',
           'reference': f'artifacts/limits_{a}_reference.npy',
           'basis': f'artifacts/limits_{a}_tolerance_justification.json', 'check': 'tolerance'} for a in ANCHORS},
    'tiny_cnn': {'model': 'artifacts/small_cnn_rk3576.rknn', 'input': 'artifacts/input.npy',
                 'reference': 'artifacts/reference.npy', 'atol': 2e-3, 'rtol': 0.05, 'check': 'tolerance'},
    'kws': {'model': 'artifacts/kws_logits_rk3576.rknn', 'input': 'artifacts/kws_input.npy',
            'reference': 'artifacts/kws_reference_logits.npy', 'atol': 0.05, 'rtol': 0.0, 'check': 'tolerance'},
    'mnv2_fp16': {'model': 'artifacts/mobilenetv2_rk3576.rknn', 'input': 'artifacts/mobilenetv2_input.npy',
                  'reference': 'artifacts/mobilenetv2_reference.npy', 'atol': 0.1, 'rtol': 0.0, 'check': 'tolerance'},
    # int8 has no derived tolerance (#38: the golden atol bounds fp16 only); held to the reference top-1,
    # max_abs_error recorded descriptively
    'mnv2_i8': {'model': 'artifacts/mobilenetv2_i8_rk3576.rknn', 'input': 'artifacts/mobilenetv2_input.npy',
                'reference': 'artifacts/mobilenetv2_reference.npy', 'atol': 0.1, 'rtol': 0.0, 'check': 'top1'},
    'resnet50': {'model': 'artifacts/resnet50_rk3576.rknn', 'input': 'artifacts/resnet50_input.npy',
                 'reference': 'artifacts/resnet50_reference.npy', 'atol': 0.06, 'rtol': 0.0, 'check': 'tolerance'},
}
PHASES = ('t_set', 't_run', 't_get', 'run_duration', 'sync', 'data_movement', 'total')


def tolerance(name, root='.'):
    """(atol, rtol, check) for a workload; anchors read their justification file."""
    w = WORKLOADS[name]
    if 'basis' in w:
        b = json.loads((Path(root) / w['basis']).read_text())
        return b['atol'], b['rtol'], w['check']
    return w['atol'], w['rtol'], w['check']


def workload_args(name, root='.'):
    atol, rtol, check = tolerance(name, root)
    w = WORKLOADS[name]
    return (f"--model {w['model']} --input {w['input']} --reference {w['reference']} "
            f'--atol {atol!r} --rtol {rtol!r} --check {check}')


# --- schedule --------------------------------------------------------------------------

def ddr_levels(with_534):
    return ((DDR_OPTIONAL_MHZ,) if with_534 else ()) + DDR_MHZ


def cell_id(npu, ddr, cpu):
    return f'N{npu}_D{ddr}_C{cpu}'


def cells(ddr_levels=DDR_MHZ):
    """Every clock cell with its invocations (workload, io, perf, variant)."""
    out = {}
    wl = list(WORKLOADS)
    for npu in NPU_MHZ:
        for ddr in ddr_levels:
            inv = [(w, 'normal', 'on', 'main') for w in wl]
            if (npu, ddr) == (REF_NPU, REF_DDR):
                inv += [(w, 'normal', 'off', 'main') for w in wl]          # COLLECT_PERF perturbation control
                inv += [(w, 'zerocopy', 'on', 'main') for w in wl]
                inv += [('resnet50', 'normal', 'on', 'q2_alone'), ('resnet50', 'normal', 'on', 'q2_corun')]
            elif npu == REF_NPU and ddr == min(ddr_levels):
                inv += [(w, 'zerocopy', 'on', 'main') for w in wl]         # zero-copy at the low DDR extreme
            out[cell_id(npu, ddr, REF_CPU)] = {'npu': npu, 'ddr': ddr, 'cpu': REF_CPU, 'invocations': inv}
    out[cell_id(REF_NPU, REF_DDR, CPU_LOW_MHZ)] = {
        'npu': REF_NPU, 'ddr': REF_DDR, 'cpu': CPU_LOW_MHZ,
        'invocations': [(w, 'normal', 'on', 'main') for w in wl]}
    return out


def invocation_id(p, cell, w, io, perf, variant):
    return f'p{p}_{cell}_{w}_{io}_{perf}_{variant}'


def schedule(seed, ddr_levels=DDR_MHZ):
    """Each pass shuffles the cell order, then each cell's invocations, with
    random.Random(seed * 10 + pass). Lines: pass cell npu ddr cpu workload io perf variant id."""
    grid = cells(ddr_levels)
    lines = []
    for p in PASSES:
        rng = random.Random(seed * 10 + p)
        order = sorted(grid)
        rng.shuffle(order)
        for c in order:
            inv = list(grid[c]['invocations'])
            rng.shuffle(inv)
            g = grid[c]
            for w, io, perf, variant in inv:
                lines.append(f"{p} {c} {g['npu']} {g['ddr']} {g['cpu']} {w} {io} {perf} {variant} "
                             f'{invocation_id(p, c, w, io, perf, variant)}')
    return lines


# --- statistics (stdlib) ------------------------------------------------------------------

def median(v):
    s = sorted(v)
    return percentile(s, 50) if s else None


def derived(row):
    """Per-call phases in us. sync and the run_duration-based phases are None
    when the driver reported no run_duration (perf off)."""
    rd = row.get('run_duration_us')
    return {'t_set': row['t_set_us'], 't_run': row['t_run_us'], 't_get': row['t_get_us'],
            'run_duration': rd, 'sync': None if rd is None else row['t_run_us'] - rd,
            'data_movement': row['t_set_us'] + row['t_get_us'],
            'total': row['t_set_us'] + row['t_run_us'] + row['t_get_us']}


def run_medians(rows):
    """[{phase: median over that run's calls}] in run order."""
    by = {}
    for r in rows:
        by.setdefault(r['run'], []).append(derived(r))
    out = []
    for run in sorted(by):
        calls = by[run]
        out.append({ph: (median([c[ph] for c in calls]) if all(c[ph] is not None for c in calls) else None)
                    for ph in PHASES})
    return out


def lstsq(X, y):
    """Ordinary least squares via the normal equations (Gauss-Jordan, partial pivoting).
    Returns the coefficient list; raises ValueError when X'X is singular."""
    k = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) for j in range(k)] + [sum(r[i] * t for r, t in zip(X, y))] for i in range(k)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            raise ValueError('singular design')
        A[col], A[piv] = A[piv], A[col]
        for r in range(k):
            if r != col:
                f = A[r][col] / A[col][col]
                A[r] = [a - f * b for a, b in zip(A[r], A[col])]
    return [A[i][k] / A[i][i] for i in range(k)]


def design(points, interaction=False):
    """points: [(npu_mhz, ddr_mhz)] -> design rows [1, x, y(, x*y)], x = 950/f_NPU, y = 2736/f_DDR."""
    rows = []
    for npu, ddr in points:
        x, y = REF_NPU / npu, REF_DDR / ddr
        rows.append([1.0, x, y] + ([x * y] if interaction else []))
    return rows


def fit(points, values):
    """Additive and interaction fits on cell values; coefficients a, b, c (and d), the
    fitted value at the reference (x = y = 1) and each cell's residual."""
    add = lstsq(design(points), values)
    inter = lstsq(design(points, True), values)
    fitted = [sum(c * v for c, v in zip(add, row)) for row in design(points)]
    t_ref = sum(add)
    return {'a': add[0], 'b': add[1], 'c': add[2], 't_ref_fit': t_ref, 'd': inter[3],
            'interaction_share': inter[3] / t_ref if t_ref else None,
            'residuals': [v - f for v, f in zip(values, fitted)]}


def ci(samples, lo=2.5, hi=97.5):
    s = sorted(x for x in samples if x is not None and math.isfinite(x))
    return [percentile(s, lo), percentile(s, hi)] if s else None


# --- loading ------------------------------------------------------------------------------

def parse_line(line):
    """A schedule line -> the invocation's registered fields."""
    p, cell, npu, ddr, cpu, w, io, perf, variant, ident = line.split()
    return {'pass': int(p), 'cell': cell, 'npu': int(npu), 'ddr': int(ddr), 'cpu': int(cpu), 'workload': w,
            'io': io, 'perf': perf, 'variant': variant, 'id': ident}


def load_invocation(d, line):
    """One invocation directory: probe rows and meta, the board script's cell,
    clock snapshots and provenance. Integrity per the registered validity rules."""
    rec = {**parse_line(line), 'dir': str(d)}
    meta = json.loads((d / 'meta.json').read_text())
    rows = jsonl(d / 'samples.jsonl')
    pre = json.loads((d / 'clocks_pre.json').read_text())
    post = json.loads((d / 'clocks_post.json').read_text())
    prov = json.loads((d / 'provenance.json').read_text())
    rec['integrity'] = integrity(rec, meta, rows, pre, post, prov)
    rec['runs'] = run_medians(rows)
    rec['temperature_mc'] = [pre.get('soc_temp_mc'), post.get('soc_temp_mc')]
    rec['sha256'] = {k: prov.get(k) for k in ('model_sha256', 'input_sha256', 'reference_sha256',
                                              'probe_sha256', 'runtime_library_sha256')}
    rec['boot_id'] = prov.get('boot_id')
    return rec


def clocks_pinned(snap, npu, ddr, cpu):
    """A clock snapshot (limits_board.sh) shows every requested level: NPU and DDR
    devfreq cur_freq = min = max = the pin, A72 policy cur = min = max = the pin."""
    want = {'npu': npu * 10 ** 6, 'ddr': ddr * 10 ** 6}
    ok = all(all(int((snap.get(k) or {}).get(f) or -1) == hz for f in ('cur_freq', 'min_freq', 'max_freq'))
             for k, hz in want.items())
    a72 = snap.get('a72') or {}
    return ok and all(int(a72.get(f) or -1) == cpu * 1000
                      for f in ('scaling_cur_freq', 'scaling_min_freq', 'scaling_max_freq'))


def rows_pinned(rows, npu, ddr, cpu, a72_submitter):
    """Every call read the pinned NPU and DDR level before and after it; an A72
    submitter's CPU also read the pinned A72 level."""
    def ok(r):
        return all(r.get(f'npu_hz_{w}') == npu * 10 ** 6 and r.get(f'ddr_hz_{w}') == ddr * 10 ** 6
                   and (not a72_submitter or r.get(f'cpu_khz_{w}') == cpu * 1000) for w in ('before', 'after'))
    return bool(rows) and all(ok(r) for r in rows)


def integrity(rec, meta, rows, pre, post, prov):
    cpus = A53_CPUS if rec['variant'].startswith('q2') else A72_CPUS
    iters, reps = PROTOCOL[1], PROTOCOL[2]
    ids = sorted((r['run'], r['iteration']) for r in rows)
    out = {
        'all_correct': meta.get('all_correct') is True and all(r.get('correct') is True for r in rows),
        'git_dirty': prov.get('git_dirty'),
        'protocol_as_registered': (meta.get('warmup'), meta.get('iterations'), meta.get('repeats')) == PROTOCOL,
        'rows_complete': ids == [(r, i) for r in range(reps) for i in range(iters)],
        'mode_as_scheduled': meta.get('io') == rec['io'] and meta.get('perf') is (rec['perf'] == 'on'),
        'run_duration_present': (all(r.get('run_duration_us') is not None for r in rows) if rec['perf'] == 'on'
                                 else all(r.get('run_duration_us') is None for r in rows)),
        'affinity_as_registered': meta.get('cpus_allowed') == cpus,
        'placement_inside_affinity': all(r.get('cpu_before') in cpus and r.get('cpu_after') in cpus for r in rows),
        'pin_held_before': clocks_pinned(pre, rec['npu'], rec['ddr'], rec['cpu']),
        'pin_held_after': clocks_pinned(post, rec['npu'], rec['ddr'], rec['cpu']),
        'pin_held_every_call': rows_pinned(rows, rec['npu'], rec['ddr'], rec['cpu'], cpus == A72_CPUS),
        'corun_as_scheduled': (prov.get('corun') is True) == (rec['variant'] == 'q2_corun'),
        'preregistration_committed': bool(prov.get('preregistration_blob')),
    }
    out['valid'] = bool(out['git_dirty'] is False and all(v for k, v in out.items() if k != 'git_dirty'))
    return out


def load_runs(root):
    root = Path(root)
    out = []
    for line in (root / 'schedule.txt').read_text().splitlines():
        if not line.strip():
            continue
        ident = line.split()[-1]
        try:
            out.append(load_invocation(root / ident, line))
        except (OSError, ValueError, KeyError) as e:      # a failed invocation is a finding, not a crash
            out.append({**parse_line(line), 'error': repr(e), 'integrity': {'valid': False}, 'runs': []})
    return out


# --- cell values and the bootstrap ------------------------------------------------------------

def key(w, npu, ddr, cpu=REF_CPU, io='normal', perf='on', variant='main'):
    return (w, npu, ddr, cpu, io, perf, variant)


def index(invocations):
    """{key: {pass: [run medians]}} over valid invocations only."""
    out = {}
    for r in invocations:
        if not r['integrity'].get('valid'):
            continue
        k = key(r['workload'], r['npu'], r['ddr'], r['cpu'], r['io'], r['perf'], r['variant'])
        out.setdefault(k, {}).setdefault(r['pass'], []).extend(r['runs'])
    return out


def cell_value(runs, phase):
    v = [r[phase] for r in runs if r.get(phase) is not None]
    return median(v) if v else None


def pooled(idx, k, passes=PASSES):
    return [r for p in passes for r in idx.get(k, {}).get(p, [])]


class Resampler:
    """Bootstrap over runs: each replicate draws, per cell, that cell's runs with
    replacement (all phases of a run stay together). Replicate 0 is the data."""
    def __init__(self, idx, seed=BOOT_SEED):
        self.idx, self.rng = idx, random.Random(seed)

    def replicate(self, keys, passes=PASSES):
        out = {}
        for k in keys:
            runs = pooled(self.idx, k, passes)
            out[k] = [self.rng.choice(runs) for _ in runs] if runs else []
        return out


def bootstrap(idx, keys, stat, n=BOOTSTRAP, passes=PASSES, seed=BOOT_SEED):
    """(point, CI, replicates) of stat({key: runs}); a replicate whose stat fails is dropped."""
    point_data = {k: pooled(idx, k, passes) for k in keys}
    point = stat(point_data)
    rs = Resampler(idx, seed)
    reps = []
    for _ in range(n):
        try:
            reps.append(stat(rs.replicate(keys, passes)))
        except (ValueError, TypeError, ZeroDivisionError):
            continue
    return point, reps


def ci_of(reps, field=None):
    return ci([r if field is None else (r or {}).get(field) for r in reps])


# --- per-workload decomposition ----------------------------------------------------------------

def grid_points(idx, w, ddr_levels):
    """(points, missing): the registered NPU x DDR grid cells with and without valid runs."""
    grid = [(npu, ddr) for npu in NPU_MHZ for ddr in ddr_levels]
    return ([g for g in grid if pooled(idx, key(w, *g))], [g for g in grid if not pooled(idx, key(w, *g))])


def workload_fit(idx, w, phase, ddr_levels, n=BOOTSTRAP):
    """Fitted only on the complete registered grid: a missing (invalid) cell is
    reported, never fitted around."""
    pts, missing = grid_points(idx, w, ddr_levels)
    if missing:
        return {'points': len(pts), 'fitted': False, 'missing_cells': [list(m) for m in missing]}
    keys = [key(w, npu, ddr) for npu, ddr in pts]

    def stat(data):
        vals = [cell_value(data[k], phase) for k in keys]
        if any(v is None for v in vals):
            raise ValueError('missing cell')
        return fit(pts, vals)
    try:
        point, reps = bootstrap(idx, keys, stat, n)
    except (ValueError, TypeError) as e:
        return {'points': len(pts), 'fitted': False, 'note': f'not fittable: {e}'}
    d_ci = ci_of(reps, 'd')
    interacting = bool(d_ci and (d_ci[0] > 0 or d_ci[1] < 0) and point['interaction_share'] is not None
                       and abs(point['interaction_share']) >= INTERACTION_MIN_SHARE)
    return {'points': len(pts), 'fitted': True, 'cells': [list(p) for p in pts], **point,
            'ci': {f: ci_of(reps, f) for f in ('a', 'b', 'c', 'd', 't_ref_fit', 'interaction_share')},
            'interacting': interacting, 'bootstrap_replicates': len(reps)}


def shares(idx, w, ddr_levels, n=BOOTSTRAP):
    """Shares of the modelled call at the reference: compute (b of run_duration),
    memory (c), NPU-fixed (a: driver-reported time that scales with neither clock),
    synchronization (median t_run - run_duration at the reference cell) and data
    movement (median t_set + t_get there)."""
    pts, missing = grid_points(idx, w, ddr_levels)
    if missing:
        raise ValueError(f'grid cells missing: {missing}')
    keys = [key(w, npu, ddr) for npu, ddr in pts]
    ref = key(w, REF_NPU, REF_DDR)

    def stat(data):
        vals = [cell_value(data[k], 'run_duration') for k in keys]
        if any(v is None for v in vals):
            raise ValueError('missing cell')
        f = fit(pts, vals)
        comp = {'compute': f['b'], 'memory': f['c'], 'npu_fixed': f['a'],
                'sync': cell_value(data[ref], 'sync'), 'data_movement': cell_value(data[ref], 'data_movement')}
        total = sum(comp.values())
        return {**{f'{k}_us': v for k, v in comp.items()}, 'modelled_total_us': total,
                'observed_total_us': cell_value(data[ref], 'total'),
                **{f'{k}_share': v / total for k, v in comp.items()}}
    try:
        point, reps = bootstrap(idx, keys, stat, n)
    except (TypeError, ZeroDivisionError) as e:   # a phase missing (e.g. no run_duration) or a zero total
        raise ValueError(f'reference cell incomplete: {e}') from e
    return {'point': point, 'ci': {f: ci_of(reps, f) for f in point}, 'bootstrap_replicates': len(reps)}


def compare(idx, k_num, k_den, phase, n=BOOTSTRAP):
    """Ratio of two cells' values of a phase, with a bootstrap CI over runs."""
    if not pooled(idx, k_num) or not pooled(idx, k_den):
        return None
    point, reps = bootstrap(idx, [k_num, k_den],
                            lambda data: cell_value(data[k_num], phase) / cell_value(data[k_den], phase), n)
    return {'ratio': point, 'ci': ci(reps)}


def effect_split(idx, k_a, k_b, n=BOOTSTRAP):
    """Decompose total(k_a) - total(k_b) into run_duration, sync and data movement,
    each with a CI; localization from the device (run_duration) share of the effect."""
    if not pooled(idx, k_a) or not pooled(idx, k_b):
        return None

    def stat(data):
        d = {ph: cell_value(data[k_a], ph) - cell_value(data[k_b], ph)
             for ph in ('total', 'run_duration', 'sync', 'data_movement')}
        d['device_share'] = d['run_duration'] / d['total'] if d['total'] else None
        return d
    point, reps = bootstrap(idx, [k_a, k_b], stat, n)
    cis = {f: ci_of(reps, f) for f in point}
    total_ci, share_ci = cis['total'], cis['device_share']
    if not total_ci or total_ci[0] <= 0 <= total_ci[1]:
        where = 'no_resolved_effect'
    elif share_ci and share_ci[0] > LOCALIZE_SPLIT:
        where = 'device'
    elif share_ci and share_ci[1] < LOCALIZE_SPLIT:
        where = 'host'
    else:
        where = 'split'
    return {'delta_us': point, 'ci': cis, 'localization': where}


def host_device_split(idx, w, n=BOOTSTRAP):
    """At the reference cell, observed: device share = run_duration / total (driver-reported
    over host wall) and host share = (sync + data movement) / total; they sum to one. Needs
    no fit, so it is defined even when compute and memory cannot be separated."""
    ref = key(w, REF_NPU, REF_DDR)
    if not pooled(idx, ref):
        return None

    def stat(data):
        total = cell_value(data[ref], 'total')
        dev = cell_value(data[ref], 'run_duration') / total
        return {'device_share': dev, 'host_share': 1 - dev}
    try:
        point, reps = bootstrap(idx, [ref], stat, n)
    except (TypeError, ZeroDivisionError):   # no run_duration, or a zero total, at the reference
        return None
    return {**point, 'ci': {f: ci_of(reps, f) for f in point}}


def dominance(split, field):
    """PASS iff the CI of the share lies at or above DOMINANT_SHARE, FAIL iff it lies below,
    UNRESOLVED if it straddles; NOT TESTABLE without the reference cell."""
    if not split or not split['ci'][field]:
        return 'NOT TESTABLE'
    lo, hi = split['ci'][field]
    return 'PASS' if lo >= DOMINANT_SHARE else 'FAIL' if hi < DOMINANT_SHARE else 'UNRESOLVED'


def combine(verdicts):
    """A prediction over several workloads: FAIL if any fails, NOT TESTABLE if any is,
    UNRESOLVED if any is, else PASS."""
    for v in ('FAIL', 'NOT TESTABLE', 'UNRESOLVED'):
        if v in verdicts:
            return v
    return 'PASS'


def predictions(idx, per_workload, n=BOOTSTRAP):
    splits = {w: host_device_split(idx, w, n) for w in P1_HOST_DOMINATED + P2_DEVICE_DOMINATED}
    p1 = {w: dominance(splits[w], 'host_share') for w in P1_HOST_DOMINATED}
    p2 = {w: dominance(splits[w], 'device_share') for w in P2_DEVICE_DOMINATED}
    rd = per_workload.get('resnet50', {}).get('fits', {}).get('run_duration', {})
    c_ci = (rd.get('ci') or {}).get('c') if rd.get('fitted') else None
    p3 = 'NOT TESTABLE' if not c_ci else 'PASS' if c_ci[0] > 0 else 'FAIL' if c_ci[1] <= 0 else 'UNRESOLVED'
    return {'P1_small_models_host_dominated': {'per_workload': p1, 'splits': {w: splits[w] for w in p1},
                                               'result': combine(p1.values())},
            'P2_large_models_device_dominated': {'per_workload': p2, 'splits': {w: splits[w] for w in p2},
                                                 'result': combine(p2.values())},
            'P3_resnet50_run_duration_has_memory_component': {'c_us': rd.get('c'), 'c_ci': c_ci, 'result': p3}}


# --- manipulation checks, per pass ------------------------------------------------------------

def per_pass_value(idx, k, phase, p):
    return cell_value(idx.get(k, {}).get(p, []), phase)


def checks(idx, ddr_levels):
    out = {}

    def per_pass(name, fn):
        res = {str(p): guarded(fn, p) for p in PASSES}
        out[name] = {'per_pass': res, 'result': overall(res)}

    def m1(p):
        slow = per_pass_value(idx, key('compute', 300, REF_DDR), 'run_duration', p)
        fast = per_pass_value(idx, key('compute', REF_NPU, REF_DDR), 'run_duration', p)
        r = slow / fast
        return r >= M1_MIN_RATIO, {'run_duration_300_us': slow, 'run_duration_950_us': fast, 'ratio': r,
                                   'min_ratio': M1_MIN_RATIO, 'ideal': REF_NPU / 300}

    def m2(p):
        slow = per_pass_value(idx, key('memory', REF_NPU, 1320), 'run_duration', p)
        fast = per_pass_value(idx, key('memory', REF_NPU, REF_DDR), 'run_duration', p)
        r = slow / fast
        return r >= M2_MIN_RATIO, {'run_duration_1320_us': slow, 'run_duration_2736_us': fast, 'ratio': r,
                                   'min_ratio': M2_MIN_RATIO, 'ideal': REF_DDR / 1320}

    def m3(p):
        vals = {f'{npu}/{ddr}': per_pass_value(idx, key('sync', npu, ddr), 'sync', p)
                for npu in NPU_MHZ for ddr in ddr_levels}
        if any(v is None for v in vals.values()):
            raise KeyError('sync anchor cell missing')
        spread = max(vals.values()) / min(vals.values()) - 1
        return spread < M3_MAX_SPREAD, {'sync_us_by_cell': vals, 'spread': spread, 'max_spread': M3_MAX_SPREAD}

    def m4(p):
        zc = per_pass_value(idx, key('datamove', REF_NPU, REF_DDR, io='zerocopy'), 'data_movement', p)
        nm = per_pass_value(idx, key('datamove', REF_NPU, REF_DDR), 'data_movement', p)
        removed = 1 - zc / nm
        return removed >= M4_MIN_REMOVED, {'normal_us': nm, 'zerocopy_us': zc, 'removed': removed,
                                           'min_removed': M4_MIN_REMOVED}

    for name, fn in (('M1_npu_pin_effective', m1), ('M2_ddr_pin_effective_npu_side', m2),
                     ('M3_sync_invariant', m3), ('M4_zerocopy_removes_data_movement', m4)):
        per_pass(name, fn)
    return out


# --- the report ---------------------------------------------------------------------------------

def analyze(invocations, ddr_levels=DDR_MHZ, n=BOOTSTRAP):
    idx = index(invocations)
    mchecks = checks(idx, ddr_levels)
    m1, m2 = mchecks['M1_npu_pin_effective']['result'], mchecks['M2_ddr_pin_effective_npu_side']['result']
    low_ddr = min(ddr_levels)
    per_workload = {}
    for w in WORKLOADS:
        ref = key(w, REF_NPU, REF_DDR)
        fits = {ph: workload_fit(idx, w, ph, ddr_levels, n) for ph in PHASES}
        rd_fit = fits['run_duration']
        if m1 != 'PASS':
            status = 'inseparable: M1 not PASS (NPU pin not shown effective); no compute/memory attribution'
        elif not rd_fit.get('fitted'):
            status = 'not fitted: grid incomplete'
        elif rd_fit['interacting']:
            status = 'interacting limits: additive run_duration model rejected; no shares'
        else:
            status = 'shares' if m2 == 'PASS' else 'shares: memory component reported but M2 not PASS'
        entry = {'status': status, 'fits': fits,
                 'reference_cell_us': {ph: cell_value(pooled(idx, ref), ph) for ph in PHASES},
                 'zerocopy': {
                     'reference': effect_split(idx, ref, key(w, REF_NPU, REF_DDR, io='zerocopy'), n),
                     'low_ddr': effect_split(idx, key(w, REF_NPU, low_ddr), key(w, REF_NPU, low_ddr, io='zerocopy'), n),
                     'data_movement_removed_reference': compare(idx, key(w, REF_NPU, REF_DDR, io='zerocopy'), ref,
                                                                'data_movement', n)},
                 'cpu_sensitivity_1008_over_2208': {
                     ph: compare(idx, key(w, REF_NPU, REF_DDR, cpu=CPU_LOW_MHZ), ref, ph, n)
                     for ph in ('sync', 'data_movement', 't_run', 'total')},
                 'ddr_sensitivity_low_over_ref': {
                     ph: compare(idx, key(w, REF_NPU, low_ddr), ref, ph, n) for ph in ('data_movement', 'sync')},
                 'perf_flag_on_over_off': {
                     ph: compare(idx, ref, key(w, REF_NPU, REF_DDR, perf='off'), ph, n)
                     for ph in ('t_run', 'data_movement', 'total')}}
        pert = entry['perf_flag_on_over_off']['t_run']
        entry['perf_flag_perturbs'] = bool(pert and pert['ci'] and not (pert['ci'][0] <= 1 <= pert['ci'][1])
                                           and abs(pert['ratio'] - 1) > PERTURB_MAX)
        if status.startswith('shares'):
            try:
                entry['shares'] = shares(idx, w, ddr_levels, n)
            except ValueError as e:
                entry['shares'] = None
                entry['status'] = f'not fitted: {e}'
        per_workload[w] = entry
    q1 = effect_split(idx, key('resnet50', REF_NPU, 1320), key('resnet50', REF_NPU, REF_DDR), n)
    q2 = effect_split(idx, key('resnet50', REF_NPU, REF_DDR, variant='q2_corun'),
                      key('resnet50', REF_NPU, REF_DDR, variant='q2_alone'), n)
    all_valid = all(r['integrity'].get('valid') for r in invocations)
    boots = sorted({r.get('boot_id') for r in invocations if r.get('boot_id')})
    decided = {'PASS', 'FAIL'}
    answered = all_valid and len(boots) == 1 and all(v['result'] in decided for v in mchecks.values())
    return {
        'manipulation_checks': mchecks,
        'predictions': predictions(idx, per_workload, n),
        'workloads': per_workload,
        'Q1_resnet50_ddr_1320_vs_2736': q1,
        'Q2_resnet50_stream_corun': q2,
        'all_invocations_valid': all_valid,
        'invalid_invocations': [r['id'] for r in invocations if not r['integrity'].get('valid')],
        'boot_ids': boots,
        'question_answered': {
            'all_invocations_valid': all_valid,
            'single_boot': len(boots) == 1,
            'checks_decided': all(v['result'] in decided for v in mchecks.values()),
            'answered': answered,
            'compute_memory_separable': m1 == 'PASS'},
        'labels': {
            'run_duration': 'driver-reported (RKNN_QUERY_PERF_RUN), NOT measured accelerator time',
            't_set/t_run/t_get': 'host CLOCK_MONOTONIC_RAW wall time of rknn_inputs_set / rknn_run / '
                                 'rknn_outputs_get (normal) or memcpy+mem_sync / rknn_run / mem_sync (zero-copy)',
            'sync': 't_run - run_duration per call (host wall minus driver-reported)',
            'data_movement': 't_set + t_get per call',
            'cell value': 'median of the cell\'s run medians (3 runs per invocation, pooled over passes)',
            'CI': f'percentile bootstrap over runs, {n} replicates, seed {BOOT_SEED}',
            'frequencies': 'devfreq/cpufreq requested levels (cur_freq); the hardware clock is NOT measured'},
    }


def summarize(root):
    """One line per invocation directory of a schedule (smoke or session): rows,
    correctness, median phases (us) and the distinct NPU/DDR/CPU levels read around
    the calls. Descriptive only; protocol and validity are not checked here."""
    root = Path(root)
    lines = []
    for line in (root / 'schedule.txt').read_text().splitlines():
        if not line.strip():
            continue
        ident = line.split()[-1]
        d = root / ident
        try:
            rows = jsonl(d / 'samples.jsonl')
        except OSError as e:
            lines.append(f'{ident:<34} NOT RUN ({e.__class__.__name__})')
            continue
        med = {ph: median([c[ph] for c in map(derived, rows)]) if rows and all(
            derived(r)[ph] is not None for r in rows) else None for ph in PHASES}
        seen = {f: sorted({r.get(f'{f}_before') for r in rows} | {r.get(f'{f}_after') for r in rows}, key=str)
                for f in ('npu_hz', 'ddr_hz', 'cpu_khz')}
        fmt = lambda v: '-' if v is None else f'{v:9.1f}'
        lines.append(f"{ident:<34} n={len(rows):<4} correct={all(r.get('correct') for r in rows)!s:<5} "
                     + ' '.join(f'{ph}={fmt(med[ph])}' for ph in ('t_set', 't_run', 't_get', 'run_duration', 'sync'))
                     + f" npu={seen['npu_hz']} ddr={seen['ddr_hz']} cpu={seen['cpu_khz']}")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('schedule')
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--ddr-534', action='store_true', help='add DDR 534 MHz to the grid')
    wa = sub.add_parser('workload-args')
    wa.add_argument('name', choices=list(WORKLOADS))
    wa.add_argument('--root', default='.')
    sm = sub.add_parser('summarize')
    sm.add_argument('root')
    an = sub.add_parser('analyze')
    an.add_argument('--runs', required=True)
    an.add_argument('--out', required=True)
    an.add_argument('--ddr-534', action='store_true')
    an.add_argument('--bootstrap', type=int, default=BOOTSTRAP)
    a = p.parse_args()
    if a.cmd == 'schedule':
        print('\n'.join(schedule(a.seed, ddr_levels(a.ddr_534))))
    elif a.cmd == 'workload-args':
        print(workload_args(a.name, a.root))
    elif a.cmd == 'summarize':
        print('\n'.join(summarize(a.root)))
    else:
        invocations = load_runs(a.runs)
        report = analyze(invocations, ddr_levels(a.ddr_534), a.bootstrap)
        report['invocations'] = [{k: v for k, v in r.items() if k != 'runs'} for r in invocations]
        Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: v['result'] for k, v in report['manipulation_checks'].items()}, indent=2))
        print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))
        for w, e in report['workloads'].items():
            print(f'{w:<10} {e["status"]}')
        print(json.dumps(report['question_answered']))



if __name__ == '__main__':
    main()
