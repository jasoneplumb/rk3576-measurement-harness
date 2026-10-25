"""The independent recomputation must agree with the harness's own statistics
on real structure, and must catch a tampered summary."""
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

import benchmark
import recompute_summary


class FakeBackend:
    def __init__(self):
        self.output = np.zeros((1, 4, 1, 1), np.float32)

    def infer(self, x):
        return self.output

    def close(self):
        pass


def make_results(tmpdir, iterations=7, repeats=3):
    x = np.zeros((1, 3, 32, 32), np.float32)
    ref = np.zeros((1, 4, 1, 1), np.float32)
    rows, reports = benchmark.run_measurement(
        FakeBackend(), 'ort', x, ref, 1, iterations, repeats,
        atol=1e-5, rtol=1e-5, trace=uuid.uuid4().hex)
    medians = [r['stages']['inference_us']['median_us'] for r in reports]
    summary = {'iterations': iterations, 'repeats': repeats,
               'all_correct': all(r['correct'] for r in rows),
               'run_reports': reports,
               'run_inference_median_us': medians,
               'run_median_range_us': max(medians) - min(medians)}
    d = Path(tmpdir)
    (d / 'ort_samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (d / 'ort_summary.json').write_text(json.dumps(summary))
    return d


class TestRecompute(unittest.TestCase):
    def test_agrees_with_harness_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            ok, mismatches = recompute_summary.verify(d)
            self.assertTrue(ok, mismatches)

    def test_detects_tampered_median(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            summary = json.loads((d / 'ort_summary.json').read_text())
            summary['run_reports'][0]['stages']['inference_us']['median_us'] += 1.0
            (d / 'ort_summary.json').write_text(json.dumps(summary))
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('median' in m for m in mismatches), mismatches)

    def test_detects_missing_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            lines = (d / 'ort_samples.jsonl').read_text().splitlines()
            (d / 'ort_samples.jsonl').write_text('\n'.join(lines[:-1]) + '\n')
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)

    def test_detects_all_correct_lie(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            rows = [json.loads(l) for l in (d / 'ort_samples.jsonl').read_text().splitlines()]
            rows[0]['correct'] = False
            (d / 'ort_samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('all_correct' in m for m in mismatches), mismatches)


def read_rows(d):
    return [json.loads(l) for l in (d / 'ort_samples.jsonl').read_text().splitlines()]


def write_rows(d, rows):
    (d / 'ort_samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


class TestStructuralChecks(unittest.TestCase):
    """Defects the summary can faithfully reflect: the samples must be sound."""

    def check(self, mutate, expect, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            rows = read_rows(d)
            mutate(rows)
            write_rows(d, rows)
            ok, mismatches = recompute_summary.verify(d, **kw)
            self.assertFalse(ok)
            self.assertTrue(any(expect in m for m in mismatches), mismatches)

    def test_duplicate_run_iteration(self):
        def mutate(rows):
            rows[3]['iteration'] = rows[2]['iteration']
        self.check(mutate, 'run 0 iteration 2: duplicated 2x')

    def test_non_contiguous_iterations(self):
        def mutate(rows):
            rows[-1]['iteration'] = 99
        self.check(mutate, 'run 2: iterations not exactly 0..6 (missing [6], unexpected [99])')

    def test_negative_stage_time(self):
        def mutate(rows):
            rows[1]['inference_us'] = -1.0
        self.check(mutate, 'run 0 iteration 1 inference_us: negative')

    def test_non_finite_stage_time(self):
        def mutate(rows):
            rows[1]['total_us'] = float('nan')  # json.dumps writes NaN
        self.check(mutate, 'run 0 iteration 1 total_us: non-finite')

    def test_missing_stage_key_is_reported_not_raised(self):
        def mutate(rows):
            del rows[1]['postprocess_us']
        self.check(mutate, 'run 0 iteration 1 postprocess_us: missing')

    def test_non_numeric_stage_value_is_reported_not_raised(self):
        def mutate(rows):
            rows[1]['preprocess_us'] = 'fast'
        self.check(mutate, "run 0 iteration 1 preprocess_us: non-numeric ('fast')")

    def test_missing_iteration_with_bad_stage_is_reported_not_raised(self):
        def mutate(rows):
            del rows[1]['iteration']
            del rows[1]['postprocess_us']
        self.check(mutate, 'sample line 2 lacks run/iteration')

    def test_stray_run_id(self):
        def mutate(rows):
            for r in rows[-7:]:
                r['run'] = 7
        self.check(mutate, 'run 7: in samples but not in run_reports')

    def test_correct_true_with_non_finite(self):
        def mutate(rows):
            rows[4]['finite'] = False
        self.check(mutate, 'run 0 iteration 4: correct=true but finite=False')

    def test_correct_true_with_shape_mismatch(self):
        def mutate(rows):
            rows[4]['shape_ok'] = False
        self.check(mutate, 'run 0 iteration 4: correct=true but shape_ok=False')

    def test_failed_samples_are_evidence_not_a_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            rows = read_rows(d)
            rows[0].update(correct=False, max_abs_error=1.0)
            write_rows(d, rows)
            summary = json.loads((d / 'ort_summary.json').read_text())
            summary['all_correct'] = False
            summary['run_reports'][0]['all_correct'] = False
            (d / 'ort_summary.json').write_text(json.dumps(summary))
            ok, mismatches = recompute_summary.verify(d)
            self.assertTrue(ok, mismatches)

    def test_repeats_below_min_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp, repeats=2)
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('repeats 2 < min-repeats 3' in m for m in mismatches), mismatches)

    def test_min_repeats_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp, repeats=1)
            ok, mismatches = recompute_summary.verify(d, min_repeats=1)
            self.assertTrue(ok, mismatches)


if __name__ == '__main__':
    unittest.main()
