"""Measurement-boundary tests: the timed region contains exactly the work it
claims and nothing else, and warm-up samples never reach measured data."""
import inspect
import sys
import time
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

import benchmark


class FakeBackend:
    def __init__(self, delay_s=0.0, output=None):
        self.calls = 0
        self.delay = delay_s
        self.output = output if output is not None else np.zeros((1, 4, 1, 1), np.float32)

    def infer(self, x):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return self.output

    def close(self):
        pass


X = np.zeros((1, 3, 32, 32), np.float32)
REF = np.zeros((1, 4, 1, 1), np.float32)


class TestTimedBoundaries(unittest.TestCase):
    def test_inference_window_contains_backend_call(self):
        durations, _, _, _ = benchmark.timed_iteration(FakeBackend(delay_s=0.005), X)
        # The 5 ms sleep must land in inference_us and only there.
        self.assertGreaterEqual(durations['inference_us'], 5000)
        self.assertLess(durations['preprocess_us'], 5000)
        self.assertLess(durations['postprocess_us'], 5000)

    def test_stage_durations_sum_to_total(self):
        durations, _, _, _ = benchmark.timed_iteration(FakeBackend(), X)
        self.assertAlmostEqual(
            durations['total_us'],
            durations['preprocess_us'] + durations['inference_us'] + durations['postprocess_us'],
            places=3)

    def test_timed_region_has_no_reference_access(self):
        # Structural guarantee: the timed function cannot compare against the
        # reference because it is never given one.
        params = list(inspect.signature(benchmark.timed_iteration).parameters)
        self.assertEqual(params, ['backend', 'x'])

    def test_warmup_excluded_from_measured_rows(self):
        backend = FakeBackend()
        warmup, iterations, repeats = 3, 4, 2
        rows, reports = benchmark.run_measurement(
            backend, 'ort', X, REF, warmup, iterations, repeats,
            atol=1e-5, rtol=1e-5, trace=uuid.uuid4().hex)
        self.assertEqual(len(rows), iterations * repeats)
        # warmup + measured + one untimed shape/dtype probe, per run
        self.assertEqual(backend.calls, (warmup + iterations + 1) * repeats)
        self.assertEqual({r['iteration'] for r in rows}, set(range(iterations)))

    def test_run_report_records_output_shape_and_dtype(self):
        rows, reports = benchmark.run_measurement(
            FakeBackend(), 'ort', X, REF, 0, 2, 1,
            atol=1e-5, rtol=1e-5, trace=uuid.uuid4().hex)
        self.assertEqual(reports[0]['output_shape'], [1, 4, 1, 1])
        self.assertEqual(reports[0]['output_dtype'], 'float32')
        self.assertTrue(reports[0]['all_correct'])


if __name__ == '__main__':
    unittest.main()
