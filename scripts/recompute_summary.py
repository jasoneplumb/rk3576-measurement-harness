#!/usr/bin/env python3
"""Independently recompute summary statistics from raw samples and compare
against the published summary. Stdlib only — deliberately no NumPy, so a NumPy
statistics bug or a summary-generation bug cannot hide itself.

It also checks that the samples themselves are sound, because a defect the
summary faithfully reflects would otherwise pass: every stage time numeric,
finite and >= 0; each (run, iteration) unique and each run's iterations exactly
0..iterations-1; the runs in the samples, in run_reports and 0..repeats-1 all
the same set; no row with correct=true but finite or shape_ok false (the rule
benchmark.evaluate() applies); repeats >= --min-repeats (G4 asks for three
independent runs); and, where a summary declares per-call placement (schema
1.3), that every row carries it and every recorded CPU lies inside the
verified cpus_allowed; and, from schema 1.4, that p90/p99 and percentile_basis
are present and match (they are checked wherever published), and from 1.5
that memory_footprint is present with a positive peak_rss_kib or null.
Samples with correct=false are recorded evidence, not a verifier failure: the
check is that the summary tells the truth about them.
Structural problems are reported, never raised.

Usage: recompute_summary.py [--min-repeats N] RESULTS_DIR [RESULTS_DIR ...]
  --min-repeats N  require at least N runs per summary (default 3)
Exit nonzero on any mismatch.
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

STAGES = ('preprocess_us', 'inference_us', 'postprocess_us', 'total_us')


def percentile(sorted_vals, q):
    """Linear interpolation on sorted data; matches numpy.percentile default."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    h = (n - 1) * q / 100.0
    lo, hi = math.floor(h), math.ceil(h)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (h - lo)


def stats(vals):
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in s) / (n - 1)) if n > 1 else None
    return {'median_us': percentile(s, 50), 'p90_us': percentile(s, 90),
            'p95_us': percentile(s, 95), 'p99_us': percentile(s, 99),
            'min_us': s[0], 'max_us': s[-1], 'mean_us': mean, 'stddev_us': std}


# Added in summary schema 1.4. Older summaries legitimately lack them; a 1.4+
# summary must carry them, and wherever they are published they are checked.
SCHEMA_1_4_KEYS = ('p90_us', 'p99_us')


def schema_at_least(summary, version):
    """True when summary['schema_version'] (dotted integers) is >= version."""
    try:
        have = tuple(int(x) for x in str(summary.get('schema_version', '0')).split('.'))
    except ValueError:
        return False
    return have >= tuple(int(x) for x in version.split('.'))


def check_memory_footprint(where, fp):
    """Schema 1.5: the footprint record exists and its peak is a positive KiB count, or null
    when the platform has no /proc (stated, not invented)."""
    if not isinstance(fp, dict):
        return [f'{where}: schema 1.5 summary has no memory_footprint']
    peak = fp.get('peak_rss_kib')
    if peak is not None and not (is_number(peak) and peak > 0):
        return [f'{where}: memory_footprint.peak_rss_kib {peak!r} is not a positive number or null']
    return []


def close(a, b, atol=1e-6, rtol=1e-9):
    if a is None or b is None:
        return a == b
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def stage_problem(row, stage):
    """Why a row's stage time is unusable, or None if it is numeric, finite, >= 0."""
    if stage not in row:
        return 'missing'
    v = row[stage]
    if not is_number(v):
        return f'non-numeric ({v!r})'
    if not math.isfinite(v):
        return f'non-finite ({v})'
    if v < 0:
        return f'negative ({v})'
    return None


def span(values, limit=5):
    shown = ', '.join(map(str, values[:limit]))
    return f'[{shown}{", ..." if len(values) > limit else ""}]'


def check_samples(where, rows, summary, min_repeats):
    """Structural checks on one samples/summary pair.

    Returns (mismatches, unsound_runs): runs whose stage values are unusable and
    whose statistics therefore cannot be recomputed.
    """
    out = []
    unsound = set()
    iterations, repeats = summary['iterations'], summary['repeats']
    if repeats < min_repeats:
        out.append(f'{where}: repeats {repeats} < min-repeats {min_repeats}')

    tagged = []
    for n, r in enumerate(rows):
        if not isinstance(r, dict) or 'run' not in r or 'iteration' not in r:
            out.append(f'{where}: sample line {n + 1} lacks run/iteration')
            if isinstance(r, dict) and 'run' in r:
                unsound.add(r['run'])  # its stage values go unchecked
            continue
        tagged.append(r)

    for r in tagged:
        run, it = r['run'], r['iteration']
        for stage in STAGES:
            problem = stage_problem(r, stage)
            if problem:
                out.append(f'{where} run {run} iteration {it} {stage}: {problem}')
                unsound.add(run)
        if r.get('correct') is True:
            for flag in ('finite', 'shape_ok'):
                if r.get(flag) is not True:
                    out.append(f'{where} run {run} iteration {it}: '
                               f'correct=true but {flag}={r.get(flag)!r}')

    ids = Counter((r['run'], r['iteration']) for r in tagged)
    for (run, it), count in sorted(ids.items(), key=repr):
        if count > 1:
            out.append(f'{where} run {run} iteration {it}: duplicated {count}x')

    by_run = {}
    for r in tagged:
        by_run.setdefault(r['run'], set()).add(r['iteration'])
    expected_iters = set(range(iterations))
    for run in sorted(by_run, key=repr):
        if by_run[run] != expected_iters:
            missing = sorted(expected_iters - by_run[run])
            extra = sorted(by_run[run] - expected_iters, key=repr)
            out.append(f'{where} run {run}: iterations not exactly 0..{iterations - 1} '
                       f'(missing {span(missing)}, unexpected {span(extra)})')

    sample_runs = set(by_run)
    report_runs = {rep.get('run') for rep in summary['run_reports']}
    want = set(range(repeats))
    for run in sorted(sample_runs - report_runs, key=repr):
        out.append(f'{where} run {run}: in samples but not in run_reports')
    for run in sorted(report_runs - want, key=repr):
        out.append(f'{where} run {run}: in run_reports but outside 0..{repeats - 1}')
    for run in sorted(want - report_runs):
        out.append(f'{where} run {run}: expected by repeats={repeats} but not in run_reports')
    return out, unsound


PLACEMENT_FIELDS = tuple(f'{k}_{when}' for when in ('before', 'after')
                         for k in ('cpu', 'cpu_khz', 'ddr_hz', 'npu_hz'))


def is_count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def check_placement(where, rows, summary):
    """Schema 1.3 per-call placement (#24), checked only where the summary
    declares it (older summaries have no such fields): every row carries the
    eight fields as non-negative integers or null (procfs/sysfs absent), and
    every recorded CPU lies inside the verified Cpus_allowed_list, so the
    affinity the summary claims held for every call it bracketed."""
    if not summary.get('placement_recorded'):
        return []
    out = []
    allowed = summary.get('cpus_allowed')
    allowed = set(allowed) if isinstance(allowed, list) else None
    for r in rows:
        tag = f"{where} run {r.get('run')} iteration {r.get('iteration')}"
        for f in PLACEMENT_FIELDS:
            if f not in r:
                out.append(f'{tag}: placement_recorded but {f} missing')
            elif r[f] is not None and not is_count(r[f]):
                out.append(f'{tag} {f}: not a non-negative integer ({r[f]!r})')
        for f in ('cpu_before', 'cpu_after'):
            if allowed is not None and is_count(r.get(f)) and r[f] not in allowed:
                out.append(f'{tag} {f}: cpu {r[f]} outside cpus_allowed {sorted(allowed)}')
    return out


def verify(results_dir, min_repeats=3):
    """Returns (ok, mismatches) for every *_samples.jsonl/*_summary.json pair."""
    d = Path(results_dir)
    mismatches = []
    pairs = sorted(d.glob('*_samples.jsonl'))
    if not pairs:
        return False, [f'{d}: no *_samples.jsonl found']
    for samples_file in pairs:
        backend = samples_file.name[:-len('_samples.jsonl')]
        summary_file = d / f'{backend}_summary.json'
        if not summary_file.exists():
            mismatches.append(f'{summary_file}: missing')
            continue
        rows = [json.loads(line) for line in samples_file.read_text().splitlines() if line.strip()]
        summary = json.loads(summary_file.read_text())
        where = f'{d}/{backend}'

        found, unsound = check_samples(where, rows, summary, min_repeats)
        mismatches += found
        rows = [r for r in rows if isinstance(r, dict) and 'run' in r]
        mismatches += check_placement(where, rows, summary)

        expected_rows = summary['iterations'] * summary['repeats']
        if len(rows) != expected_rows:
            mismatches.append(f'{where}: {len(rows)} samples, summary declares {expected_rows}')
        if summary['all_correct'] != all(r.get('correct') is True for r in rows):
            mismatches.append(f'{where}: all_correct does not match raw samples')

        requires_1_4 = schema_at_least(summary, '1.4')
        basis = summary.get('percentile_basis')
        if requires_1_4 and not isinstance(basis, dict):
            mismatches.append(f'{where}: schema {summary.get("schema_version")} summary has no percentile_basis')
        elif isinstance(basis, dict) and basis.get('samples_per_run') != summary['iterations']:
            mismatches.append(f'{where}: percentile_basis.samples_per_run {basis.get("samples_per_run")} '
                              f'!= iterations {summary["iterations"]}')

        if schema_at_least(summary, '1.5'):
            mismatches += check_memory_footprint(where, summary.get('memory_footprint'))

        medians = []
        skipped = False
        for report in summary['run_reports']:
            run = report['run']
            run_rows = [r for r in rows if r['run'] == run]
            if not run_rows:
                mismatches.append(f'{where} run {run}: no raw samples')
                skipped = True
                continue
            if report['all_correct'] != all(r.get('correct') is True for r in run_rows):
                mismatches.append(f'{where} run {run}: all_correct mismatch')
            if run in unsound:
                skipped = True  # already reported; statistics are undefined
                continue
            for stage in STAGES:
                mine = stats([r[stage] for r in run_rows])
                theirs = report['stages'][stage]
                for key, val in mine.items():
                    if key in SCHEMA_1_4_KEYS and key not in theirs and not requires_1_4:
                        continue
                    if not close(val, theirs.get(key)):
                        mismatches.append(
                            f'{where} run {run} {stage}.{key}: '
                            f'recomputed {val} != published {theirs.get(key)}')
            medians.append(stats([r['inference_us'] for r in run_rows])['median_us'])
        if medians and not skipped:
            for got, pub in zip(medians, summary['run_inference_median_us']):
                if not close(got, pub):
                    mismatches.append(f'{where}: run median {got} != published {pub}')
            if not close(max(medians) - min(medians), summary['run_median_range_us']):
                mismatches.append(f'{where}: run_median_range_us mismatch')
    return not mismatches, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dirs', nargs='+', metavar='RESULTS_DIR')
    parser.add_argument('--min-repeats', type=int, default=3, metavar='N',
                        help='require at least N runs per summary (default: 3)')
    args = parser.parse_args()
    all_ok = True
    for d in args.results_dirs:
        ok, mismatches = verify(d, args.min_repeats)
        all_ok &= ok
        status = 'PASS' if ok else 'FAIL'
        print(f'{status}: {d}')
        for m in mismatches:
            print(f'  {m}')
    if not all_ok:
        raise SystemExit('FAIL: published summaries disagree with raw samples')
    print('PASS: all summaries independently recomputed from raw samples')


if __name__ == '__main__':
    main()
