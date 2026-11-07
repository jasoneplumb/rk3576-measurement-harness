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


def rewrite_summary(d, edit):
    summary = json.loads((d / 'ort_summary.json').read_text())
    edit(summary)
    (d / 'ort_summary.json').write_text(json.dumps(summary))


class TestPercentilesSchema14(unittest.TestCase):
    """#99: p90/p99 are published and independently recomputed; summaries
    written before schema 1.4 stay valid without them."""

    def test_stdlib_matches_numpy_at_small_n(self):
        for vals in ([5.0], [3.0, 1.0], [9.0, 1.0, 4.0, 4.0, 7.0, 2.0, 8.0],
                     [float(v) for v in range(200)]):
            mine = recompute_summary.stats(vals)
            theirs = benchmark.percentiles(vals)
            for key in ('median_us', 'p90_us', 'p95_us', 'p99_us'):
                self.assertTrue(recompute_summary.close(mine[key], theirs[key]), (vals, key))

    def test_reports_carry_p90_p99(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            stages = json.loads((d / 'ort_summary.json').read_text())['run_reports'][0]['stages']
            for stage in recompute_summary.STAGES:
                self.assertIn('p90_us', stages[stage])
                self.assertIn('p99_us', stages[stage])

    def test_legacy_summary_without_new_keys_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)

            def strip(summary):
                summary['schema_version'] = '1.3'
                for report in summary['run_reports']:
                    for stage in report['stages'].values():
                        stage.pop('p90_us'); stage.pop('p99_us')
            rewrite_summary(d, strip)
            ok, mismatches = recompute_summary.verify(d)
            self.assertTrue(ok, mismatches)

    def test_schema_14_missing_p90_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)

            def drop(summary):
                summary['schema_version'] = '1.4'
                summary['percentile_basis'] = benchmark.percentile_basis(summary['iterations'])
                summary['run_reports'][0]['stages']['inference_us'].pop('p90_us')
            rewrite_summary(d, drop)
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('p90_us' in m for m in mismatches), mismatches)

    def test_tampered_p90_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            rewrite_summary(d, lambda s: s['run_reports'][1]['stages']['total_us'].__setitem__(
                'p90_us', s['run_reports'][1]['stages']['total_us']['p90_us'] + 1.0))
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('total_us.p90_us' in m for m in mismatches), mismatches)

    def test_schema_14_requires_percentile_basis(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            rewrite_summary(d, lambda s: s.__setitem__('schema_version', '1.4'))
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('percentile_basis' in m for m in mismatches), mismatches)

    def test_percentile_basis_must_match_iterations(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)

            def wrong(summary):
                summary['schema_version'] = '1.4'
                summary['percentile_basis'] = benchmark.percentile_basis(summary['iterations'] + 1)
            rewrite_summary(d, wrong)
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('samples_per_run' in m for m in mismatches), mismatches)

    def test_percentile_basis_reference_size(self):
        self.assertFalse(benchmark.percentile_basis(200)['reaches_reference_sample_size'])
        self.assertTrue(benchmark.percentile_basis(1024)['reaches_reference_sample_size'])


class TestMemoryFootprint(unittest.TestCase):
    """#100: process peak memory is recorded once after the run and verified from schema 1.5."""

    def test_reads_vmhwm_and_model_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = Path(tmp) / 'status'
            status.write_text('Name:\tpython3\nVmPeak:\t  900 kB\nVmHWM:\t  4321 kB\nVmRSS:\t 100 kB\n')
            model = Path(tmp) / 'm.onnx'
            model.write_bytes(b'x' * 37)
            fp = benchmark.memory_footprint([str(model), None, str(Path(tmp) / 'absent')], status=str(status))
            self.assertEqual(fp['peak_rss_kib'], 4321)
            self.assertEqual(fp['model_bytes'], {str(model): 37})
            self.assertGreater(fp['ru_maxrss_kib'], 0)

    def test_missing_proc_gives_null_not_a_guess(self):
        fp = benchmark.memory_footprint([], status='/nonexistent/status')
        self.assertIsNone(fp['peak_rss_kib'])

    def _schema15(self, tmp, fp):
        d = make_results(tmp)

        def edit(summary):
            summary['schema_version'] = '1.5'
            summary['percentile_basis'] = benchmark.percentile_basis(summary['iterations'])
            if fp is not None:
                summary['memory_footprint'] = fp
        rewrite_summary(d, edit)
        return recompute_summary.verify(d)

    def test_schema_15_with_footprint_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok, mismatches = self._schema15(tmp, benchmark.memory_footprint([]))
            self.assertTrue(ok, mismatches)

    def test_schema_15_requires_footprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok, mismatches = self._schema15(tmp, None)
            self.assertFalse(ok)
            self.assertTrue(any('memory_footprint' in m for m in mismatches), mismatches)

    def test_schema_15_rejects_bad_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok, mismatches = self._schema15(tmp, {'peak_rss_kib': -5})
            self.assertFalse(ok)
            self.assertTrue(any('peak_rss_kib' in m for m in mismatches), mismatches)

    def test_schema_15_accepts_null_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok, mismatches = self._schema15(tmp, {'peak_rss_kib': None})
            self.assertTrue(ok, mismatches)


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
