"""The MobileNetV2 correctness contract (issue #38).

MobileNetV2 is the third point on the classification size curve, so the point
of these tests is that it shares ResNet50's contract and preprocessing rather
than growing its own: same ImageNet normalization, same ORT-reference +
simulator-tolerance rules. cv2 lives only in the convert image, so anything
needing it is skipped here.
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

import prepare_mobilenetv2 as mnv2
import prepare_resnet50 as rn50

HAS_CV2 = importlib.util.find_spec('cv2') is not None
JUSTIFICATION = ROOT / 'artifacts' / 'mobilenetv2_tolerance_justification.json'


class TestSharedPreprocessing(unittest.TestCase):
    """The size curve must vary the model, not the preprocessing."""

    def test_normalization_is_literally_resnet50s(self):
        self.assertIs(mnv2.normalize, rn50.normalize)
        np.testing.assert_array_equal(mnv2.MEAN, rn50.MEAN)
        np.testing.assert_array_equal(mnv2.STD, rn50.STD)

    def test_imagenet_constants_are_the_zoo_values_scaled_to_0_255(self):
        np.testing.assert_allclose(mnv2.MEAN / 255.0, [0.485, 0.456, 0.406], rtol=1e-6)
        np.testing.assert_allclose(mnv2.STD / 255.0, [0.229, 0.224, 0.225], rtol=1e-6)

    def test_input_geometry_is_the_models(self):
        self.assertEqual(mnv2.INPUT_HW, (224, 224))


class TestPins(unittest.TestCase):
    def test_pins_are_full_sha256_and_distinct_from_resnet50s(self):
        for pin in (mnv2.ONNX_SHA256, mnv2.IMAGE_SHA256):
            self.assertRegex(pin, r'^[0-9a-f]{64}$')
        self.assertNotEqual(mnv2.ONNX_SHA256, rn50.ONNX_SHA256)
        self.assertNotEqual(mnv2.IMAGE_SHA256, rn50.IMAGE_SHA256)

    def test_zoo_commit_matches_resnet50s(self):
        # Both workloads are taken from one zoo tree; a silent divergence here
        # would mean the curve mixes model-zoo revisions.
        self.assertEqual(mnv2.ZOO_COMMIT, rn50.ZOO_COMMIT)


@unittest.skipUnless(HAS_CV2, 'cv2 is only in the convert image')
class TestPreprocess(unittest.TestCase):
    def test_resizes_non_square_input_and_emits_nchw_float32(self):
        bgr = np.zeros((333, 500, 3), np.uint8)
        x = mnv2.preprocess(bgr)
        self.assertEqual(x.shape, (1, 3, 224, 224))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags['C_CONTIGUOUS'])

    def test_converts_bgr_to_rgb(self):
        # A pure-blue BGR image must land in the RGB *blue* channel (index 2),
        # which is the correction over the zoo demo's straight BGR feed.
        bgr = np.zeros((333, 500, 3), np.uint8)
        bgr[..., 0] = 255
        x = mnv2.preprocess(bgr)
        self.assertAlmostEqual(float(x[0, 2, 100, 100]), (1 - 0.406) / 0.225, places=4)
        self.assertAlmostEqual(float(x[0, 0, 100, 100]), -0.485 / 0.229, places=4)

    def test_rejects_a_non_colour_image(self):
        with self.assertRaisesRegex(SystemExit, 'colour image'):
            mnv2.preprocess(np.zeros((333, 500), np.uint8))
        with self.assertRaisesRegex(SystemExit, 'colour image'):
            mnv2.preprocess(None)


@unittest.skipUnless(JUSTIFICATION.exists(), 'run `make mobilenetv2` first (artifacts/ is gitignored)')
class TestJustificationArtifact(unittest.TestCase):
    """What the committed pre-registration (2c) will pin."""

    @classmethod
    def setUpClass(cls):
        cls.b = json.loads(JUSTIFICATION.read_text())

    def test_tolerance_is_simulator_derived_and_absolute_only(self):
        self.assertGreater(self.b['atol'], 0.0)
        self.assertEqual(self.b['rtol'], 0.0)
        self.assertGreaterEqual(self.b['atol_over_deviation'], 4.0)

    def test_records_logit_semantics_and_the_colour_order_divergence(self):
        self.assertIn('logits', self.b['output_semantics'])
        self.assertIn('RGB', self.b['preprocessing']['colour_order'])

    def test_simulator_agrees_with_the_reference_top1(self):
        self.assertTrue(self.b['simulator_vs_reference']['top1_match'])

    def test_shapes_are_the_single_image_contract(self):
        self.assertEqual(self.b['input_shape'], [1, 3, 224, 224])
        self.assertEqual(self.b['reference_shape'], [1, 1000])


if __name__ == '__main__':
    unittest.main()
