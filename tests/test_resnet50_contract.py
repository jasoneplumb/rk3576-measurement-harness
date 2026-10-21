"""The ResNet50 correctness contract (issue #17) replaces the NumPy oracle with
an ORT reference + simulator-derived tolerance; its rules must hold exactly."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from prepare_resnet50 import normalize
from simulator_tolerance import MAX_FRACTION_OF_PEAK, choose_atol, justify
from probe_output import class_agreement, topk


class TestChooseAtol(unittest.TestCase):
    def test_rounds_up_to_one_significant_figure(self):
        self.assertEqual(choose_atol(0.012908384203910828), 0.06)  # 4x = 0.0516
        self.assertEqual(choose_atol(1.15e-6), 5e-6)                # 4x = 4.6e-6

    def test_exact_value_is_not_bumped(self):
        self.assertEqual(choose_atol(0.0125), 0.05)

    def test_never_below_margin(self):
        for dev in (3.3e-7, 0.0021, 0.0129, 0.7, 12.0):
            self.assertGreaterEqual(choose_atol(dev), 4 * dev)

    def test_rejects_nonpositive_deviation(self):
        # zero deviation gives no empirical scale; refuse rather than invent one
        for dev in (0.0, -1.0, float('nan')):
            with self.assertRaises(ValueError):
                choose_atol(dev)


class TestJustify(unittest.TestCase):
    REF = np.array([0.0, 10.0, -3.0, 2.0], np.float32)

    def test_accepts_small_deviation_with_matching_top1(self):
        b = justify(self.REF + np.array([0.01, -0.01, 0.0, 0.0]), self.REF)
        self.assertEqual(b['rtol'], 0.0)
        self.assertGreaterEqual(b['atol_over_deviation'], 4.0)
        self.assertLessEqual(b['atol_fraction_of_peak'], MAX_FRACTION_OF_PEAK)
        self.assertTrue(b['simulator_vs_reference']['top1_match'])

    def test_rejects_tolerance_that_cannot_discriminate(self):
        with self.assertRaisesRegex(SystemExit, 'exceeds'):
            justify(self.REF + np.array([0.0, 0.0, 1.0, 0.0]), self.REF)  # atol 4 > 2.5

    def test_rejects_top1_disagreement(self):
        # near-tie: a 0.01 deviation (atol 0.04, well under 25% of peak) flips
        # top-1, so only the top-1 branch can reject
        ref = np.array([0.0, 10.0, -3.0, 9.99], np.float32)
        sim = np.array([0.0, 9.99, -3.0, 10.0], np.float32)
        with self.assertRaisesRegex(SystemExit, 'top-1'):
            justify(sim, ref)


class TestNormalize(unittest.TestCase):
    def test_layout_dtype_and_imagenet_stats(self):
        img = np.zeros((224, 224, 3), np.uint8)
        img[..., 0] = 255
        x = normalize(img)
        self.assertEqual(x.shape, (1, 3, 224, 224))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags['C_CONTIGUOUS'])
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), (1 - 0.485) / 0.229, places=5)
        self.assertAlmostEqual(float(x[0, 2, 5, 7]), -0.406 / 0.225, places=5)


class TestClassAgreement(unittest.TestCase):
    def test_topk_order_and_ties(self):
        self.assertEqual(topk([1.0, 5.0, 5.0, 2.0], 3), [1, 2, 3])

    def test_agreement_fields(self):
        ref = np.arange(10, dtype=np.float32)
        out = ref.copy()
        out[[9, 8]] = out[[8, 9]]  # swap top two classes
        c = class_agreement(out, ref)
        self.assertFalse(c['top1_match'])
        self.assertEqual(c['top5_overlap'], 5)
        self.assertEqual(c['top1_reference'], 9)


if __name__ == '__main__':
    unittest.main()
