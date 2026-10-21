"""The KWS slice (issue #3): the stored input is the upstream int8 MFCC sample,
dequantized exactly; ONNX conversion fidelity is enforced against TensorFlow."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from benchmark import ORT_DEFAULT_ATOL
from prepare_kws import (COEFFS, FRAMES, LABELS, canonical_names, cross_check, dequantize,
                         label_of, nhwc_to_nchw, parse_int8_sample)


def c_source(rows):
    body = ',\n'.join('  {' + ','.join(str(v) for v in r) + '}' for r in rows)
    return ('/* header {not a row} */\n#include "kws/kws_input_data.h"\n'
            '// comment {also not a row}\n'
            f'const int8_t g_kws_inputs[kNumKwsTestInputs][kKwsInputSize] = {{\n{body}\n}};\n')


class TestParseInt8Sample(unittest.TestCase):
    def test_parses_single_row_ignoring_comments(self):
        row = [(i % 256) - 128 for i in range(FRAMES * COEFFS)]
        q = parse_int8_sample(c_source([row]))
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(q.tolist(), row)

    def test_rejects_wrong_count_multiple_rows_and_range(self):
        n = FRAMES * COEFFS
        for rows in ([[0] * (n - 1)], [[0] * n, [0] * n], [[0] * (n - 1) + [128]]):
            with self.assertRaises(ValueError):
                parse_int8_sample(c_source(rows))

    def test_rejects_missing_initializer(self):
        with self.assertRaises(ValueError):
            parse_int8_sample('const int8_t other[1][2] = {{1,2}};')


class TestDequantize(unittest.TestCase):
    def test_affine_and_float32(self):
        x = dequantize(np.array([-128, 83, 127], np.int8), 0.5, 83)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x.tolist(), [-105.5, 0.0, 22.0])

    def test_rejects_nonpositive_scale(self):
        with self.assertRaises(ValueError):
            dequantize(np.zeros(3, np.int8), 0.0, 0)


class TestLayout(unittest.TestCase):
    def test_nhwc_to_nchw_preserves_frame_coefficient_order(self):
        x = np.arange(FRAMES * COEFFS, dtype=np.float32).reshape(1, FRAMES, COEFFS, 1)
        y = nhwc_to_nchw(x)
        self.assertEqual(y.shape, (1, 1, FRAMES, COEFFS))
        self.assertTrue(y.flags['C_CONTIGUOUS'])
        self.assertEqual(y.reshape(-1).tolist(), x.reshape(-1).tolist())

    def test_rejects_other_shapes(self):
        with self.assertRaises(ValueError):
            nhwc_to_nchw(np.zeros((1, 1, FRAMES, COEFFS), np.float32))


class TestLabels(unittest.TestCase):
    def test_upstream_class_order(self):
        self.assertEqual(len(LABELS), 12)
        out = np.zeros(12, np.float32)
        out[5] = 1.0
        self.assertEqual(label_of(out), 'on')


class TestCanonicalNames(unittest.TestCase):
    """tf2onnx's generated-name counter varies run to run; the canonical form
    must not."""
    @staticmethod
    def model(counter):
        from onnx import TensorProto, helper, numpy_helper
        c = f'const_fold_opt__{counter}'
        g = helper.make_graph(
            [helper.make_node('Add', ['x', c], [f'Add__{counter + 1}:0'], name=f'Add__{counter + 2}'),
             helper.make_node('Relu', [f'Add__{counter + 1}:0'], ['y'])], 'g',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [2])],
            [numpy_helper.from_array(np.ones(2, np.float32), 'b_bias'),
             numpy_helper.from_array(np.full(2, 3.0, np.float32), c)])
        return helper.make_model(g)

    def test_counter_variants_serialize_identically(self):
        a = canonical_names(self.model(66)).SerializeToString()
        b = canonical_names(self.model(68)).SerializeToString()
        self.assertEqual(a, b)

    def test_idempotent_and_consistent(self):
        import onnx
        m = canonical_names(self.model(66))
        onnx.checker.check_model(m)
        self.assertEqual(canonical_names(onnx.load_from_string(m.SerializeToString())), m)
        self.assertEqual([t.name for t in m.graph.initializer], ['b_bias', 'const_fold_opt__k1'])
        self.assertEqual(list(m.graph.node[0].output), list(m.graph.node[1].input))
        self.assertEqual(list(m.graph.node[1].output), ['y'])


class TestCrossCheck(unittest.TestCase):
    TF = np.array([1e-6, 0.99, 0.009, 9e-4], np.float32)

    def test_accepts_fp32_level_agreement(self):
        c = cross_check(self.TF + np.float32(1e-9), self.TF)
        self.assertLess(c['ort_vs_tensorflow_max_abs_deviation'], ORT_DEFAULT_ATOL)
        self.assertTrue(c['ort_vs_tensorflow']['top1_match'])

    def test_rejects_deviation_beyond_ort_tolerance(self):
        # the size of the gap seen against the hybrid-quantized "float32" tflite
        with self.assertRaisesRegex(SystemExit, 'exceeds'):
            cross_check(self.TF + np.array([0, 0, 0, 1.3e-5], np.float32), self.TF)

    def test_rejects_size_mismatch(self):
        with self.assertRaisesRegex(SystemExit, 'elements'):
            cross_check(self.TF[:3], self.TF)


if __name__ == '__main__':
    unittest.main()
