"""KWS Stage 1 (issue #3): the fp16 output-stage model and both contracts it
defines must hold exactly; they are fixed before the Stage 1 board run."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from fp16_output_stage import (FP16_MIN_NORMAL, FP16_STEP_BELOW_ONE, analyze, check_fp16_softmax,
                               describe_fp16_softmax, fp16_rounding_floor, fp16_softmax_bound,
                               fp16_ulp, is_fp16_representable, softmax, softmax_relative_bound)
from simulator_tolerance import choose_atol, justify

# Stage 0 (docs/results-kws-baseline.md): ORT fp32 reference probabilities
# (rounded) and the board's fp16 softmax output, class order of LABELS.
STAGE0_REF = np.array([3.0e-12, 2.0e-9, 2.5e-7, 1.0e-10, 3.95e-5, 0.9999485,
                       5.0e-9, 1.0e-10, 4.0e-12, 1.0e-10, 5.0e-12, 1.14e-5])
STAGE0_BOARD = np.full(12, FP16_MIN_NORMAL)
STAGE0_BOARD[5] = 1.0 - FP16_STEP_BELOW_ONE


class TestFp16Ulp(unittest.TestCase):
    def test_known_binades(self):
        self.assertEqual(fp16_ulp(1.0), 2.0 ** -10)
        self.assertEqual(fp16_ulp(0.9999485), 2.0 ** -11)     # just below 1.0
        self.assertEqual(fp16_ulp(-15.245), 2.0 ** -7)        # sign-symmetric
        self.assertEqual(fp16_ulp(FP16_MIN_NORMAL), 2.0 ** -24)
        self.assertEqual(fp16_ulp(1e-6), 2.0 ** -24)          # subnormal step

    def test_matches_numpy_spacing_on_normal_fp16_values(self):
        rng = np.random.default_rng(0)
        v = rng.uniform(FP16_MIN_NORMAL, 60000.0, 1000).astype(np.float16)
        self.assertTrue(np.array_equal(fp16_ulp(v), np.spacing(v).astype(np.float64)))


class TestRoundingFloor(unittest.TestCase):
    def test_half_ulp_of_largest_magnitude(self):
        self.assertEqual(fp16_rounding_floor([-15.245, 11.26, -0.11]), 2.0 ** -8)

    def test_bounds_actual_fp16_rounding(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(-20.0, 20.0, 1000)
        err = np.abs(x.astype(np.float16).astype(np.float64) - x)
        self.assertLessEqual(err.max(), fp16_rounding_floor(x))


class TestRepresentable(unittest.TestCase):
    def test_values(self):
        got = is_fp16_representable([FP16_MIN_NORMAL, 1 - FP16_STEP_BELOW_ONE, 65504.0, 0.1, 1e6, 2.0 ** -24])
        self.assertEqual(got.tolist(), [True, True, True, False, False, True])


class TestSoftmax(unittest.TestCase):
    def test_normalized_and_shift_invariant(self):
        z = np.array([-15.2, 11.3, 1.1, -0.1])
        p = softmax(z)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=15)
        self.assertTrue(np.allclose(p, softmax(z + 100.0), rtol=1e-12, atol=0))
        self.assertTrue(np.allclose(p, np.exp(z) / np.exp(z).sum(), rtol=1e-12, atol=0))

    def test_relative_bound_holds_for_random_perturbations(self):
        rng = np.random.default_rng(2)
        delta = 0.05
        bound = softmax_relative_bound(delta)
        for _ in range(200):
            z = rng.uniform(-16, 12, 12)
            dz = rng.uniform(-delta, delta, 12)
            dz[rng.integers(12)] = delta  # include an extreme move
            p, q = softmax(z), softmax(z + dz)
            self.assertLessEqual(float((np.abs(q - p) / p).max()), bound * (1 + 1e-12))

    def test_relative_bound_is_tight(self):
        # one tiny class moves up by delta, the dominant class down by delta
        delta = 0.05
        z = np.array([20.0, -20.0])
        q = softmax(z + np.array([-delta, delta]))
        rel = q[1] / softmax(z)[1] - 1
        self.assertGreater(rel, 0.999 * softmax_relative_bound(delta))
        self.assertEqual(softmax_relative_bound(0.0), 0.0)
        self.assertAlmostEqual(softmax_relative_bound(0.05), math.expm1(0.1))
        with self.assertRaises(ValueError):
            softmax_relative_bound(-1e-3)


class TestContractP(unittest.TestCase):
    def test_bound_is_min_normal_or_one_ulp(self):
        self.assertEqual(fp16_softmax_bound([1e-9, 0.01, 0.9999485]).tolist(),
                         [FP16_MIN_NORMAL, FP16_MIN_NORMAL, 2.0 ** -11])

    def test_stage0_board_vector_is_inside_contract_p(self):
        # a retrodiction: contract P was formulated after this vector was seen
        c = check_fp16_softmax(STAGE0_BOARD, STAGE0_REF)
        self.assertTrue(c['correct'])
        self.assertLess(c['max_error_over_bound'], 1.0)

    def test_flush_to_zero_is_also_inside(self):
        out = np.where(STAGE0_REF < FP16_MIN_NORMAL, 0.0, STAGE0_BOARD)
        self.assertTrue(check_fp16_softmax(out, STAGE0_REF)['correct'])

    def test_rejects_wrong_outputs(self):
        two_steps = STAGE0_BOARD.copy()
        two_steps[5] = 1.0 - 2 * FP16_STEP_BELOW_ONE
        high_floor = STAGE0_BOARD.copy()
        high_floor[2] = 2 * FP16_MIN_NORMAL
        swapped = STAGE0_BOARD[::-1].copy()
        nan = STAGE0_BOARD.copy()
        nan[0] = np.nan
        for out in (two_steps, high_floor, swapped, nan, STAGE0_BOARD[:11]):
            self.assertFalse(check_fp16_softmax(out, STAGE0_REF)['correct'])


class TestDescribe(unittest.TestCase):
    def test_stage0_output_stage(self):
        d = describe_fp16_softmax(STAGE0_BOARD, STAGE0_REF)
        self.assertTrue(d['all_fp16_representable'])
        self.assertEqual(d['reference_below_min_normal'], 11)
        self.assertEqual(d['below_min_normal_output_at_min_normal'], 11)
        self.assertEqual(d['output_subnormal'], 0)
        self.assertEqual(d['output_zero'], 0)
        self.assertEqual(d['peak_round_to_nearest_fp16'], 1.0)
        self.assertEqual(d['peak_output_steps_below_one'], 1.0)
        self.assertEqual(d['peak_output_steps_from_nearest'], 1.0)
        self.assertAlmostEqual(d['output_sum'], 1 + 11 * FP16_MIN_NORMAL - FP16_STEP_BELOW_ONE)


class TestJustifyFloor(unittest.TestCase):
    REF = np.array([-15.0, 11.0, 1.0, -0.1])

    def test_floor_raises_scale_above_lucky_simulator(self):
        b = justify(self.REF + np.array([0.0, 1e-4, 0.0, 0.0]), self.REF, floor=2.0 ** -8)
        self.assertEqual(b['tolerance_scale_source'], 'analytic_floor')
        self.assertEqual(b['atol'], choose_atol(2.0 ** -8))

    def test_simulator_dominates_when_larger(self):
        b = justify(self.REF + np.array([0.0, 0.0109, 0.0, 0.0]), self.REF, floor=2.0 ** -8)
        self.assertEqual(b['tolerance_scale_source'], 'simulator')
        self.assertEqual(b['atol'], 0.05)

    def test_zero_simulator_deviation_needs_floor(self):
        self.assertIsNone(justify(self.REF, self.REF, floor=2.0 ** -8)['atol_over_deviation'])
        with self.assertRaises(ValueError):
            justify(self.REF, self.REF)

    def test_no_floor_keeps_stage0_keys(self):
        self.assertNotIn('analytic_floor', justify(self.REF + 0.01, self.REF))


class TestAnalyze(unittest.TestCase):
    REF_LOGITS = np.log(STAGE0_REF)  # softmax(log p) == p since sum(p) ~ 1

    BASIS = {'atol': 0.05, 'rtol': 0.0}

    @staticmethod
    def probe(outputs):
        # the probe's own 'correct' (its --atol) is deliberately absent: analyze()
        # must re-evaluate against the justified tolerance
        return {'calls': [{'output': list(o)} for o in outputs], 'model_sha256': 'm',
                'reference_sha256': 'r', 'input_sha256': 'i', 'runtime_library': None}

    def analyze_logits(self, z):
        return analyze(self.probe([z, z]), self.probe([STAGE0_BOARD] * 2), self.BASIS,
                       self.REF_LOGITS, softmax(self.REF_LOGITS))

    def test_board_like_probes(self):
        z = self.REF_LOGITS + 0.01
        z[5] -= 0.02
        a = self.analyze_logits(z)
        self.assertTrue(a['contract_L_logits']['all_correct'])
        self.assertTrue(a['contract_L_logits']['calls_identical'])
        self.assertTrue(a['host_softmax_of_board_logits']['all_within_relative_bound'])
        self.assertTrue(a['contract_P_fp16_softmax']['all_correct'])
        self.assertEqual(a['fp16_output_stage_vs_reference']['output_at_min_normal'], 11)

    def test_logits_beyond_atol_fail_contract_l(self):
        z = self.REF_LOGITS.copy()
        z[0] += 0.06
        self.assertFalse(self.analyze_logits(z)['contract_L_logits']['all_correct'])

    def test_requires_recorded_outputs(self):
        p = self.probe([self.REF_LOGITS])
        del p['calls'][0]['output']
        with self.assertRaisesRegex(SystemExit, 'record-outputs'):
            analyze(p, p, {'atol': 0.05, 'rtol': 0.0}, self.REF_LOGITS, STAGE0_REF)


if __name__ == '__main__':
    unittest.main()
