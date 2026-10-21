"""Analysis functions for the multi-context experiment must be correct pure
functions of the request records — they carry the experiment's conclusions."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from multicontext_experiment import ARMS, analyze, arm_metrics, overlap_stats, worker


def req(ctx, t0, t1, arm='arm1_core0', repeat=0, correct=True):
    return {'arm': arm, 'repeat': repeat, 'context_id': ctx, 'seq': 0,
            't_submit_ns': t0, 't_complete_ns': t1,
            'latency_us': (t1 - t0) / 1000, 'correct': correct,
            'finite': True, 'shape_ok': True, 'max_abs_error': 0.0}


class TestOverlap(unittest.TestCase):
    def test_single_context_never_overlaps(self):
        rows = [req('a', 0, 100), req('a', 100, 200)]
        self.assertEqual(overlap_stats(rows)['overlap_ns'], 0)

    def test_full_overlap_two_contexts(self):
        rows = [req('a', 0, 100), req('b', 0, 100)]
        s = overlap_stats(rows)
        self.assertEqual(s['overlap_ns'], 100)
        self.assertAlmostEqual(s['overlap_fraction'], 1.0)

    def test_half_overlap(self):
        # a: [0,100), b: [50,150) -> overlap 50 of window 150
        s = overlap_stats([req('a', 0, 100), req('b', 50, 150)])
        self.assertEqual(s['overlap_ns'], 50)
        self.assertAlmostEqual(s['overlap_fraction'], 50 / 150)

    def test_same_context_concurrency_not_counted(self):
        # two in-flight requests from ONE context must not count as overlap
        s = overlap_stats([req('a', 0, 100), req('a', 20, 80)])
        self.assertEqual(s['overlap_ns'], 0)


class TestArmMetrics(unittest.TestCase):
    def test_throughput_and_window(self):
        rows = [req('a', 0, 500_000_000), req('a', 500_000_000, 1_000_000_000)]
        m = arm_metrics(rows)
        self.assertAlmostEqual(m['window_s'], 1.0)
        self.assertAlmostEqual(m['throughput_rps'], 2.0)
        self.assertTrue(m['all_correct'])
        self.assertIsNone(m['fairness'])  # single context

    def test_invalid_requests_excluded_from_throughput(self):
        rows = [req('a', 0, 1_000_000_000), req('a', 0, 1_000_000_000, correct=False)]
        m = arm_metrics(rows)
        self.assertAlmostEqual(m['throughput_rps'], 1.0)
        self.assertFalse(m['all_correct'])

    def test_fairness_two_contexts(self):
        rows = [req('a', 0, 10), req('a', 10, 20), req('b', 0, 20)]
        self.assertAlmostEqual(arm_metrics(rows)['fairness'], 0.5)
        self.assertIn('host_observed_overlap', arm_metrics(rows))


class TestWorker(unittest.TestCase):
    X = np.zeros((1, 3, 32, 32), np.float32)
    REF = np.zeros(4, np.float32)

    def test_exception_is_captured_not_swallowed(self):
        class Crashing:
            def infer(self, x):
                raise RuntimeError('boom')
        out = {}
        worker('ctx0', Crashing(), self.X, self.REF, 3, 1e-5, 1e-5,
               threading.Barrier(1), out)
        self.assertEqual(out['ctx0']['rows'], [])
        self.assertIn('boom', out['ctx0']['error'])

    def test_successful_stream_has_no_error(self):
        class Ok:
            def infer(self, x):
                return np.zeros((1, 4, 1, 1), np.float32)
        out = {}
        worker('ctx0', Ok(), self.X, self.REF, 3, 1e-5, 1e-5,
               threading.Barrier(1), out)
        self.assertIsNone(out['ctx0']['error'])
        self.assertEqual(len(out['ctx0']['rows']), 3)
        self.assertTrue(all(r['correct'] for r in out['ctx0']['rows']))


class TestAnalyze(unittest.TestCase):
    def test_scaling_comparisons(self):
        rows = []
        # arm1: 2 requests over 1s -> 2 rps; arm3: 4 over 1s -> 4 rps (x2)
        for arm, n_ctx in [('arm1_core0', 1), ('arm3_core0_core1', 2)]:
            for c in range(n_ctx):
                rows += [req(f'ctx{c}', 0, 500_000_000, arm=arm),
                         req(f'ctx{c}', 500_000_000, 1_000_000_000, arm=arm)]
        config = {'arms': ['arm1_core0', 'arm3_core0_core1']}
        a = analyze(rows, config)
        self.assertAlmostEqual(
            a['comparisons']['scaling_2ctx_separate_cores_vs_1ctx'], 2.0)
        self.assertIn('host-observed', a['evidence_strength'])

    def test_arm_matrix_matches_handoff(self):
        self.assertEqual(ARMS['arm3_core0_core1'], ['0', '1'])
        self.assertEqual(ARMS['arm5_core0_core0_control'], ['0', '0'])
        self.assertEqual(ARMS['arm4_core0_1'], ['0_1'])


if __name__ == '__main__':
    unittest.main()
