#!/usr/bin/env python3
"""Issue #104: how much of one inference call is limited by compute, memory,
synchronization and data movement? (docs/preregistration-limits.md)

The method manipulates clocks per phase; it adds no counter. scripts/
rknn_phase_probe.c times each call's phases on the host clock (t_set, t_run,
t_get) and, only when the context collects perf data, reads the DRIVER-REPORTED
run_duration. scripts/limits_board.sh pins the NPU devfreq, the DDR devfreq
(dmc) and the A72 policy (min = max) per clock cell, and runs the probe once per
(workload, I/O mode, perf flag, variant) in each cell.

Timing cells run with COLLECT_PERF OFF: the board smoke showed the flag adds
18-31 % to rknn_run (#105). run_duration comes only from separate perf-on
invocations at the reference cell; they are labelled perturbed and
driver-reported, and enter no fit.

Definitions (each one is a manipulation, not a label):
  compute          component of perf-off t_run that scales with 950 / f_NPU (b)
  memory           component of perf-off t_run that scales with 2736 / f_DDR (c)
  synchronization  the fixed per-call cost: the fit intercept a of perf-off t_run
                   (scales with neither clock), with its CI; and the near-empty
                   sync anchor's perf-off t_run with its sensitivity to the NPU,
                   DDR and A72 clocks
  data movement    t_set + t_get; normal minus zero-copy I/O
Fit per workload and phase on cell medians: t = a + b*(950/f_NPU) + c*(2736/f_DDR),
plus an interaction term d*(950/f_NPU)*(2736/f_DDR) to test the additive model.
Shares at the reference point (NPU 950 / DDR 2736 / A72 2208 MHz) with
bootstrap CIs over runs (each run = 200 measured calls).

t_run - run_duration (driver_gap) is reported as a diagnostic only, from the
perf-on cells: the smoke showed it is a few us in every cell, so it does not
measure synchronization.

run_duration is driver-reported, never measured accelerator time. Stdlib only,
so it runs on the host over pulled board results.

  schedule --seed N                  the registered invocation order (board script input)
  workloads                          every workload name, one per line
  reference                          the reference cell: NPU DDR A72 MHz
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
DDR_MHZ = (534, 1320, 1968, 2736)   # 534 held in the smoke and is the only level with memory leverage
REF_NPU, REF_DDR, REF_CPU = 950, 2736, 2208
LOW_DDR = min(DDR_MHZ)
CPU_LOW_MHZ = 1008              # the one A72 sensitivity cell, at the reference NPU/DDR corner
A72_CPUS = [4, 5, 6, 7]
A53_CPUS = [0, 1, 2, 3]         # Q2 submitter, as #20 (STREAM on the A72 cluster)
PROTOCOL = (30, 200, 3)         # warm-up, iterations, repeats per invocation
PASSES = (1, 2)
BOOTSTRAP = 2000
BOOT_SEED = 104

# Manipulation-check thresholds: half the post-fix smoke effect (perf off, 2026-11-11, NOT DATA),
# rounded down to 0.05 (docs/preregistration-limits.md):
#   threshold = 1 + floor_0.05((smoke ratio - 1) / 2), or floor_0.05(smoke removed / 2) for M4.
M1_MIN_RATIO = 1.60             # compute anchor t_run(NPU 300) / t_run(950) at DDR 2736; smoke 2.28 (ideal 3.17)
M2_MIN_RATIO = 1.90             # memory anchor t_run(DDR 534) / t_run(2736) at NPU 950; smoke 2.81 (ideal 5.12)
M3_MIN_RATIO = 1.45             # datamove anchor t_set + t_get, A72 1008 / 2208; smoke 1.98 (ideal 2.19)
M4_MIN_REMOVED = 0.45           # datamove anchor: 1 - (t_set+t_get)_zerocopy / (t_set+t_get)_normal at the
                                # reference; smoke 0.956
INTERACTION_MIN_SHARE = 0.05    # |d| / fitted t at the reference: an interaction smaller than this is not practical
PERTURB_MAX = 0.05              # COLLECT_PERF on/off: |t_run(on) / t_run(off) - 1| above this (CI excluding 1) flags it
LOCALIZE_SPLIT = 0.5            # Q1/Q2: t_run share of an effect above / below this, CI-wise
DOMINANT_SHARE = 0.5            # P1/P2: share of the modelled reference call, CI-wise
P1_FIXED_DOMINATED = ('tiny_cnn', 'kws')
P2_CLOCK_DOMINATED = ('resnet50', 'mnv2_fp16')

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
# Every derived per-call phase; run_duration and driver_gap exist only on perf-on rows.
PHASES = ('t_set', 't_run', 't_get', 'data_movement', 'total', 'run_duration', 'driver_gap')
FIT_PHASES = ('t_run', 't_set', 't_get', 'data_movement', 'total')     # perf-off grid fits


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

def cell_id(npu, ddr, cpu):
    return f'N{npu}_D{ddr}_C{cpu}'


def cells():
    """Every clock cell with its invocations (workload, io, perf, variant). Every timing
    invocation runs with COLLECT_PERF off; the perf-on invocations (reference cell only)
    are the perturbed, driver-reported run_duration diagnostic."""
    out = {}
    wl = list(WORKLOADS)
    for npu in NPU_MHZ:
        for ddr in DDR_MHZ:
            inv = [(w, 'normal', 'off', 'main') for w in wl]
            if (npu, ddr) == (REF_NPU, REF_DDR):
                inv += [(w, 'normal', 'on', 'main') for w in wl]           # run_duration, perturbed
                inv += [(w, 'zerocopy', 'off', 'main') for w in wl]
                inv += [('resnet50', 'normal', 'off', 'q2_alone'), ('resnet50', 'normal', 'off', 'q2_corun')]
            elif (npu, ddr) == (REF_NPU, LOW_DDR):
                inv += [(w, 'zerocopy', 'off', 'main') for w in wl]        # zero-copy at the low DDR extreme
            out[cell_id(npu, ddr, REF_CPU)] = {'npu': npu, 'ddr': ddr, 'cpu': REF_CPU, 'invocations': inv}
    out[cell_id(REF_NPU, REF_DDR, CPU_LOW_MHZ)] = {
        'npu': REF_NPU, 'ddr': REF_DDR, 'cpu': CPU_LOW_MHZ,
        'invocations': [(w, 'normal', 'off', 'main') for w in wl]}
    return out


def invocation_id(p, cell, w, io, perf, variant):
    return f'p{p}_{cell}_{w}_{io}_{perf}_{variant}'


def schedule(seed):
    """Each pass shuffles the cell order, then each cell's invocations, with
    random.Random(seed * 10 + pass). Lines: pass cell npu ddr cpu workload io perf variant id."""
    grid = cells()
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
    """Per-call phases in us. run_duration and driver_gap are None when the driver
    reported no run_duration (perf off)."""
    rd = row.get('run_duration_us')
    return {'t_set': row['t_set_us'], 't_run': row['t_run_us'], 't_get': row['t_get_us'],
            'data_movement': row['t_set_us'] + row['t_get_us'],
            'total': row['t_set_us'] + row['t_run_us'] + row['t_get_us'],
            'run_duration': rd, 'driver_gap': None if rd is None else row['t_run_us'] - rd}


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
        # board stability: an invocation spanning a boot is void (provenance, both snapshots: one boot id)
        # shared board: no other project's process (limits_board.sh FOREIGN) before or after the invocation
        'no_foreign_processes': pre.get('foreign_processes') == [] and post.get('foreign_processes') == [],
        'single_boot_invocation': bool(prov.get('boot_id')) and prov.get('boot_id') == pre.get('boot_id')
                                  == post.get('boot_id'),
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

def key(w, npu=REF_NPU, ddr=REF_DDR, cpu=REF_CPU, io='normal', perf='off', variant='main'):
    """An invocation's cell key; the default is the uninstrumented (perf-off) reference."""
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
    """(point, replicates) of stat({key: runs}); a replicate whose stat fails is dropped."""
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

def grid_points(idx, w):
    """(points, missing): the registered NPU x DDR grid cells with and without valid perf-off runs."""
    grid = [(npu, ddr) for npu in NPU_MHZ for ddr in DDR_MHZ]
    return ([g for g in grid if pooled(idx, key(w, *g))], [g for g in grid if not pooled(idx, key(w, *g))])


def workload_fit(idx, w, phase, n=BOOTSTRAP):
    """Fitted only on the complete registered grid: a missing (invalid) cell is
    reported, never fitted around."""
    pts, missing = grid_points(idx, w)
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


SHARE_PARTS = ('compute', 'memory', 'sync', 'data_movement')


def shares(idx, w, n=BOOTSTRAP):
    """Shares of the modelled perf-off call at the reference: compute (b of the t_run
    fit), memory (c), synchronization (a: the fixed per-call cost that scales with
    neither clock) and data movement (median t_set + t_get at the reference cell).
    Also the two sums the predictions test: clock-scaled (b + c) and fixed + data
    movement (a + t_set + t_get)."""
    pts, missing = grid_points(idx, w)
    if missing:
        raise ValueError(f'grid cells missing: {missing}')
    keys = [key(w, npu, ddr) for npu, ddr in pts]
    ref = key(w)

    def stat(data):
        vals = [cell_value(data[k], 't_run') for k in keys]
        if any(v is None for v in vals):
            raise ValueError('missing cell')
        f = fit(pts, vals)
        comp = dict(zip(SHARE_PARTS, (f['b'], f['c'], f['a'], cell_value(data[ref], 'data_movement'))))
        total = sum(comp.values())
        return {**{f'{k}_us': v for k, v in comp.items()}, 'modelled_total_us': total,
                'observed_total_us': cell_value(data[ref], 'total'),
                **{f'{k}_share': v / total for k, v in comp.items()},
                'clock_scaled_share': (comp['compute'] + comp['memory']) / total,
                'fixed_and_data_movement_share': (comp['sync'] + comp['data_movement']) / total}
    try:
        point, reps = bootstrap(idx, keys, stat, n)
    except (TypeError, ZeroDivisionError) as e:   # a phase missing at the reference, or a zero total
        raise ValueError(f'reference cell incomplete: {e}') from e
    return {'point': point, 'ci': {f: ci_of(reps, f) for f in point}, 'bootstrap_replicates': len(reps)}


def value(idx, k, phase, n=BOOTSTRAP):
    """One cell's value of a phase, with a bootstrap CI over runs."""
    if not pooled(idx, k):
        return None
    point, reps = bootstrap(idx, [k], lambda data: cell_value(data[k], phase), n)
    return None if point is None else {'us': point, 'ci': ci(reps)}


def compare(idx, k_num, k_den, phase, n=BOOTSTRAP):
    """Ratio of two cells' values of a phase, with a bootstrap CI over runs."""
    if not pooled(idx, k_num) or not pooled(idx, k_den):
        return None
    try:
        point, reps = bootstrap(idx, [k_num, k_den],
                                lambda data: cell_value(data[k_num], phase) / cell_value(data[k_den], phase), n)
    except (TypeError, ZeroDivisionError):     # the phase is absent in one cell (e.g. run_duration with perf off)
        return None
    return {'ratio': point, 'ci': ci(reps)}


def effect_split(idx, k_a, k_b, n=BOOTSTRAP):
    """Decompose total(k_a) - total(k_b) into t_run (the rknn_run wall, perf off) and
    data movement (t_set + t_get), each with a CI; localization from the t_run share
    of the effect."""
    if not pooled(idx, k_a) or not pooled(idx, k_b):
        return None

    def stat(data):
        d = {ph: cell_value(data[k_a], ph) - cell_value(data[k_b], ph)
             for ph in ('total', 't_run', 't_set', 't_get', 'data_movement')}
        d['t_run_share'] = d['t_run'] / d['total'] if d['total'] else None
        return d
    point, reps = bootstrap(idx, [k_a, k_b], stat, n)
    cis = {f: ci_of(reps, f) for f in point}
    total_ci, share_ci = cis['total'], cis['t_run_share']
    if not total_ci or total_ci[0] <= 0 <= total_ci[1]:
        where = 'no_resolved_effect'
    elif share_ci and share_ci[0] > LOCALIZE_SPLIT:
        where = 'run'
    elif share_ci and share_ci[1] < LOCALIZE_SPLIT:
        where = 'data_movement'
    else:
        where = 'split'
    return {'delta_us': point, 'ci': cis, 'localization': where}


def driver_diagnostic(idx, w, n=BOOTSTRAP):
    """At the reference cell, from the perf-on invocation only (perturbed): the
    driver-reported run_duration, t_run - run_duration, and the perf-on / perf-off
    ratio of t_run. A diagnostic; it enters no fit, share or prediction."""
    on = key(w, perf='on')
    if not pooled(idx, on):
        return None
    pert = compare(idx, on, key(w), 't_run', n)
    return {'run_duration_us': value(idx, on, 'run_duration', n), 'driver_gap_us': value(idx, on, 'driver_gap', n),
            't_run_perf_on_us': value(idx, on, 't_run', n), 't_run_on_over_off': pert,
            'perf_flag_perturbs': bool(pert and pert['ci'] and not (pert['ci'][0] <= 1 <= pert['ci'][1])
                                       and abs(pert['ratio'] - 1) > PERTURB_MAX),
            'label': 'perf-on (COLLECT_PERF) invocation: perturbed; run_duration is driver-reported, '
                     'NOT measured accelerator time'}


def sensitivities(idx, w, n=BOOTSTRAP):
    """Ratios of one workload's perf-off phases to the reference under each single
    manipulation, with CIs. For an anchor this is its purity, reported as an outcome."""
    ref = key(w)
    ratio = lambda k, ph: compare(idx, k, ref, ph, n)
    return {'npu_300_over_950': {ph: ratio(key(w, npu=300), ph) for ph in ('t_run', 'data_movement')},
            'ddr_low_over_ref': {ph: ratio(key(w, ddr=LOW_DDR), ph) for ph in ('t_run', 'data_movement')},
            'cpu_1008_over_2208': {ph: ratio(key(w, cpu=CPU_LOW_MHZ), ph)
                                   for ph in ('t_run', 'data_movement', 'total')},
            'zerocopy_over_normal': {ph: ratio(key(w, io='zerocopy'), ph) for ph in ('t_run', 'data_movement')}}


def synchronization(idx, per_workload, n=BOOTSTRAP):
    """The fixed per-call cost: the near-empty sync anchor's perf-off t_run at the
    reference and its clock sensitivity; and every workload's t_run fit intercept a."""
    return {'sync_anchor_t_run_reference': value(idx, key('sync'), 't_run', n),
            'sync_anchor_sensitivity': sensitivities(idx, 'sync', n),
            'intercept_a_by_workload': {
                w: ({'a_us': e['fits']['t_run']['a'], 'ci': e['fits']['t_run']['ci']['a']}
                    if e['fits']['t_run'].get('fitted') else None) for w, e in per_workload.items()},
            'label': 'synchronization = fixed per-call cost: the t_run fit intercept a (scales with neither '
                     'the NPU nor the DDR clock) and the sync anchor\'s perf-off t_run; t_run - run_duration '
                     'is a diagnostic only'}


def dominance(sh, field):
    """PASS iff the CI of the share lies at or above DOMINANT_SHARE, FAIL iff it lies below,
    UNRESOLVED if it straddles; NOT TESTABLE without shares."""
    cis = (sh or {}).get('ci') or {}
    if not cis.get(field):
        return 'NOT TESTABLE'
    lo, hi = cis[field]
    return 'PASS' if lo >= DOMINANT_SHARE else 'FAIL' if hi < DOMINANT_SHARE else 'UNRESOLVED'


def combine(verdicts):
    """A prediction over several workloads: FAIL if any fails, NOT TESTABLE if any is,
    UNRESOLVED if any is, else PASS."""
    for v in ('FAIL', 'NOT TESTABLE', 'UNRESOLVED'):
        if v in verdicts:
            return v
    return 'PASS'


def predictions(per_workload):
    sh = lambda w: per_workload.get(w, {}).get('shares')
    p1 = {w: dominance(sh(w), 'fixed_and_data_movement_share') for w in P1_FIXED_DOMINATED}
    p2 = {w: dominance(sh(w), 'clock_scaled_share') for w in P2_CLOCK_DOMINATED}
    tr = per_workload.get('resnet50', {}).get('fits', {}).get('t_run', {})
    c_ci = (tr.get('ci') or {}).get('c') if tr.get('fitted') else None
    p3 = 'NOT TESTABLE' if not c_ci else 'PASS' if c_ci[0] > 0 else 'FAIL' if c_ci[1] <= 0 else 'UNRESOLVED'
    return {'P1_small_models_fixed_and_data_movement_dominated': {'per_workload': p1, 'result': combine(p1.values())},
            'P2_large_models_clock_scaled_dominated': {'per_workload': p2, 'result': combine(p2.values())},
            'P3_resnet50_t_run_has_memory_component': {'c_us': tr.get('c'), 'c_ci': c_ci, 'result': p3}}


# --- manipulation checks, per pass ------------------------------------------------------------

def per_pass_value(idx, k, phase, p):
    return cell_value(idx.get(k, {}).get(p, []), phase)


def ratio_check(idx, k_num, k_den, phase, threshold, p, ideal):
    num, den = per_pass_value(idx, k_num, phase, p), per_pass_value(idx, k_den, phase, p)
    r = num / den
    return r >= threshold, {'numerator_us': num, 'denominator_us': den, 'ratio': r, 'min_ratio': threshold,
                            'ideal': ideal}


def checks(idx):
    """M1-M4: does each manipulation act? All on perf-off cells, per pass."""
    def m1(p):
        return ratio_check(idx, key('compute', npu=300), key('compute'), 't_run', M1_MIN_RATIO, p, REF_NPU / 300)

    def m2(p):
        return ratio_check(idx, key('memory', ddr=LOW_DDR), key('memory'), 't_run', M2_MIN_RATIO, p,
                           REF_DDR / LOW_DDR)

    def m3(p):
        return ratio_check(idx, key('datamove', cpu=CPU_LOW_MHZ), key('datamove'), 'data_movement', M3_MIN_RATIO,
                           p, REF_CPU / CPU_LOW_MHZ)

    def m4(p):
        zc = per_pass_value(idx, key('datamove', io='zerocopy'), 'data_movement', p)
        nm = per_pass_value(idx, key('datamove'), 'data_movement', p)
        removed = 1 - zc / nm
        return removed >= M4_MIN_REMOVED, {'normal_us': nm, 'zerocopy_us': zc, 'removed': removed,
                                           'min_removed': M4_MIN_REMOVED}

    out = {}
    for name, fn in (('M1_npu_pin_acts', m1), ('M2_ddr_pin_acts_npu_side', m2), ('M3_cpu_pin_acts_host_side', m3),
                     ('M4_zerocopy_removes_data_movement', m4)):
        res = {str(p): guarded(fn, p) for p in PASSES}
        out[name] = {'per_pass': res, 'result': overall(res)}
    return out


# --- the report ---------------------------------------------------------------------------------

def analyze(invocations, n=BOOTSTRAP):
    idx = index(invocations)
    mchecks = checks(idx)
    m1, m2 = mchecks['M1_npu_pin_acts']['result'], mchecks['M2_ddr_pin_acts_npu_side']['result']
    per_workload = {}
    for w in WORKLOADS:
        ref = key(w)
        fits = {ph: workload_fit(idx, w, ph, n) for ph in FIT_PHASES}
        tr_fit = fits['t_run']
        if m1 != 'PASS':
            status = 'inseparable: M1 not PASS (NPU pin not shown to act); no compute/memory attribution'
        elif not tr_fit.get('fitted'):
            status = 'not fitted: grid incomplete'
        elif tr_fit['interacting']:
            status = 'interacting limits: additive t_run model rejected; no shares'
        else:
            status = 'shares' if m2 == 'PASS' else 'shares: memory component reported but M2 not PASS'
        entry = {'status': status, 'fits': fits,
                 'reference_cell_us': {ph: cell_value(pooled(idx, ref), ph) for ph in FIT_PHASES},
                 'zerocopy': {
                     'reference': effect_split(idx, ref, key(w, io='zerocopy'), n),
                     'low_ddr': effect_split(idx, key(w, ddr=LOW_DDR), key(w, ddr=LOW_DDR, io='zerocopy'), n)},
                 'sensitivity': sensitivities(idx, w, n),
                 'driver_diagnostic': driver_diagnostic(idx, w, n)}
        if status.startswith('shares'):
            try:
                entry['shares'] = shares(idx, w, n)
            except ValueError as e:
                entry['shares'] = None
                entry['status'] = f'not fitted: {e}'
        per_workload[w] = entry
    q1 = effect_split(idx, key('resnet50', ddr=1320), key('resnet50'), n)
    q2 = effect_split(idx, key('resnet50', variant='q2_corun'), key('resnet50', variant='q2_alone'), n)
    all_valid = all(r['integrity'].get('valid') for r in invocations)
    boots = sorted({r.get('boot_id') for r in invocations if r.get('boot_id')})
    decided = {'PASS', 'FAIL'}
    answered = all_valid and all(v['result'] in decided for v in mchecks.values())
    return {
        'manipulation_checks': mchecks,
        'predictions': predictions(per_workload),
        'synchronization': synchronization(idx, per_workload, n),
        'anchor_purity': {a: per_workload[a]['sensitivity'] for a in ANCHORS},
        'workloads': per_workload,
        'Q1_resnet50_ddr_1320_vs_2736': q1,
        'Q2_resnet50_stream_corun': q2,
        'all_invocations_valid': all_valid,
        'invalid_invocations': [r['id'] for r in invocations if not r['integrity'].get('valid')],
        'boot_ids': boots,
        'question_answered': {
            'all_invocations_valid': all_valid,
            'boots': len(boots),            # > 1: a resumed session; each invocation lies inside one boot
            'checks_decided': all(v['result'] in decided for v in mchecks.values()),
            'answered': answered,
            'compute_memory_separable': m1 == 'PASS'},
        'labels': {
            'timing': 'every fit, share, check, Q and P uses COLLECT_PERF-off invocations only',
            'run_duration': 'driver-reported (RKNN_QUERY_PERF_RUN), NOT measured accelerator time; only from the '
                            'perf-on reference invocations, which the flag perturbs',
            't_set/t_run/t_get': 'host CLOCK_MONOTONIC_RAW wall time of rknn_inputs_set / rknn_run / '
                                 'rknn_outputs_get (normal) or memcpy+mem_sync / rknn_run / mem_sync (zero-copy)',
            'sync': 'fixed per-call cost: intercept a of the perf-off t_run fit, and the sync anchor\'s t_run',
            'driver_gap': 't_run - run_duration on perf-on calls: a diagnostic, not synchronization',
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
        perf = 'on' if rows and rows[0].get('perf') else 'off'
        lines.append(f"{ident:<34} n={len(rows):<4} perf={perf:<3} correct={all(r.get('correct') for r in rows)!s:<5} "
                     + ' '.join(f'{ph}={fmt(med[ph])}' for ph in ('t_set', 't_run', 't_get', 'run_duration',
                                                                 'driver_gap'))
                     + f" npu={seen['npu_hz']} ddr={seen['ddr_hz']} cpu={seen['cpu_khz']}")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('schedule')
    s.add_argument('--seed', type=int, required=True)
    sub.add_parser('workloads')
    sub.add_parser('reference')
    wa = sub.add_parser('workload-args')
    wa.add_argument('name', choices=list(WORKLOADS))
    wa.add_argument('--root', default='.')
    sm = sub.add_parser('summarize')
    sm.add_argument('root')
    an = sub.add_parser('analyze')
    an.add_argument('--runs', required=True)
    an.add_argument('--out', required=True)
    an.add_argument('--bootstrap', type=int, default=BOOTSTRAP)
    a = p.parse_args()
    if a.cmd == 'schedule':
        print('\n'.join(schedule(a.seed)))
    elif a.cmd == 'workloads':
        print('\n'.join(WORKLOADS))
    elif a.cmd == 'reference':
        print(REF_NPU, REF_DDR, REF_CPU)
    elif a.cmd == 'workload-args':
        print(workload_args(a.name, a.root))
    elif a.cmd == 'summarize':
        print('\n'.join(summarize(a.root)))
    else:
        invocations = load_runs(a.runs)
        report = analyze(invocations, a.bootstrap)
        report['invocations'] = [{k: v for k, v in r.items() if k != 'runs'} for r in invocations]
        Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: v['result'] for k, v in report['manipulation_checks'].items()}, indent=2))
        print(json.dumps({k: v['result'] for k, v in report['predictions'].items()}, indent=2))
        for w, e in report['workloads'].items():
            print(f'{w:<10} {e["status"]}')
        print(json.dumps(report['question_answered']))


if __name__ == '__main__':
    main()
