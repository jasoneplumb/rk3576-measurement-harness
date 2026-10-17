#!/usr/bin/env python3
"""Independently recompute summary statistics from raw samples and compare
against the published summary. Stdlib only — deliberately no NumPy, so a NumPy
statistics bug or a summary-generation bug cannot hide itself.

Usage: recompute_summary.py RESULTS_DIR [RESULTS_DIR ...]
Exit nonzero on any mismatch.
"""
import json
import math
import sys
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
    return {'median_us': percentile(s, 50), 'p95_us': percentile(s, 95),
            'min_us': s[0], 'max_us': s[-1], 'mean_us': mean, 'stddev_us': std}


def close(a, b, atol=1e-6, rtol=1e-9):
    if a is None or b is None:
        return a == b
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def verify(results_dir):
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

        expected_rows = summary['iterations'] * summary['repeats']
        if len(rows) != expected_rows:
            mismatches.append(f'{where}: {len(rows)} samples, summary declares {expected_rows}')
        if summary['all_correct'] != all(r['correct'] for r in rows):
            mismatches.append(f'{where}: all_correct does not match raw samples')

        medians = []
        for report in summary['run_reports']:
            run = report['run']
            run_rows = [r for r in rows if r['run'] == run]
            if not run_rows:
                mismatches.append(f'{where} run {run}: no raw samples')
                continue
            if report['all_correct'] != all(r['correct'] for r in run_rows):
                mismatches.append(f'{where} run {run}: all_correct mismatch')
            for stage in STAGES:
                mine = stats([r[stage] for r in run_rows])
                theirs = report['stages'][stage]
                for key, val in mine.items():
                    if not close(val, theirs.get(key)):
                        mismatches.append(
                            f'{where} run {run} {stage}.{key}: '
                            f'recomputed {val} != published {theirs.get(key)}')
            medians.append(stats([r['inference_us'] for r in run_rows])['median_us'])
        if medians:
            for got, pub in zip(medians, summary['run_inference_median_us']):
                if not close(got, pub):
                    mismatches.append(f'{where}: run median {got} != published {pub}')
            if not close(max(medians) - min(medians), summary['run_median_range_us']):
                mismatches.append(f'{where}: run_median_range_us mismatch')
    return not mismatches, mismatches


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    all_ok = True
    for d in sys.argv[1:]:
        ok, mismatches = verify(d)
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
