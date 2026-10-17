"""Output-validation tests: malformed backend output is a recorded failure,
never a crash, and never a silent pass."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from benchmark import evaluate

REF = np.array([0.1, -0.2, 0.3, 0.0], np.float32)


class TestEvaluate(unittest.TestCase):
    def test_exact_match(self):
        r = evaluate(REF.copy(), REF, atol=1e-5, rtol=1e-5)
        self.assertTrue(r['correct'] and r['finite'] and r['shape_ok'])
        self.assertEqual(r['max_abs_error'], 0.0)

    def test_within_tolerance(self):
        r = evaluate(REF + 5e-6, REF, atol=1e-5, rtol=1e-5)
        self.assertTrue(r['correct'])

    def test_outside_tolerance(self):
        r = evaluate(REF + 0.5, REF, atol=1e-5, rtol=1e-5)
        self.assertFalse(r['correct'])
        self.assertAlmostEqual(r['max_abs_error'], 0.5, places=5)

    def test_nan_output_fails_finite(self):
        bad = REF.copy()
        bad[1] = np.nan
        r = evaluate(bad, REF, atol=1e5, rtol=1e5)  # huge tolerance must not save NaN
        self.assertFalse(r['finite'])
        self.assertFalse(r['correct'])
        self.assertIsNone(r['max_abs_error'])

    def test_inf_output_fails_finite(self):
        bad = REF.copy()
        bad[0] = np.inf
        r = evaluate(bad, REF, atol=1e5, rtol=1e5)
        self.assertFalse(r['finite'])
        self.assertFalse(r['correct'])

    def test_wrong_element_count_fails_without_raising(self):
        r = evaluate(np.zeros(3, np.float32), REF, atol=1e5, rtol=1e5)
        self.assertFalse(r['shape_ok'])
        self.assertFalse(r['correct'])
        self.assertIsNone(r['max_abs_error'])


if __name__ == '__main__':
    unittest.main()
