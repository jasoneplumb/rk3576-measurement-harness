"""KWS Stage 2 corpus statistics and per-clip contracts (issue #3): Wilson
intervals, exact McNemar, confusion matrices, contract L per clip (Stage 1's
derivation applied per clip), and contract P."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from corpus_eval import (accuracy, clip_tolerance, confusion_matrix, contract_l, contract_p,
                         mcnemar_exact, paired, per_class_recall, per_clip, softmax_output_post_hoc,
                         summarize_contract, top1_margin, wilson_interval)
from fp16_output_stage import FP16_MIN_NORMAL


class TestWilson(unittest.TestCase):
    def test_textbook_values(self):
        lo, hi = wilson_interval(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)

    def test_edges_stay_inside_unit_interval(self):
        self.assertEqual(wilson_interval(0, 10)[0], 0.0)
        self.assertAlmostEqual(wilson_interval(0, 10)[1], 0.2775, places=4)
        lo, hi = wilson_interval(10, 10)
        self.assertAlmostEqual(lo, 0.7225, places=4)
        self.assertEqual(hi, 1.0)

    def test_narrows_with_n_and_contains_estimate(self):
        a, b = wilson_interval(92, 100), wilson_interval(920, 1000)
        self.assertLess(b[1] - b[0], a[1] - a[0])
        self.assertTrue(b[0] < 0.92 < b[1])

    def test_rejects_invalid_counts(self):
        for k, n in ((1, 0), (-1, 5), (6, 5)):
            with self.assertRaises(ValueError):
                wilson_interval(k, n)


class TestMcNemar(unittest.TestCase):
    def test_exact_two_sided(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(8, 3), 2 * (1 + 11 + 55 + 165) / 2 ** 11)
        self.assertEqual(mcnemar_exact(0, 6), 2 / 2 ** 6)
        self.assertEqual(mcnemar_exact(3, 3), 1.0)
        self.assertEqual(mcnemar_exact(2, 9), mcnemar_exact(9, 2))

    def test_paired_counts_discordant_correctness(self):
        true, host, board = [0, 1, 2, 3], [0, 1, 0, 3], [0, 2, 2, 3]
        r = paired(true, host, board)
        self.assertEqual(r['top1_agreement']['k'], 2)
        self.assertEqual((r['host_correct_board_wrong'], r['board_correct_host_wrong']), (1, 1))


class TestConfusion(unittest.TestCase):
    def test_rows_are_true_columns_predicted(self):
        m = confusion_matrix([0, 0, 1, 2], [0, 1, 1, 1], n_classes=3)
        self.assertEqual(m, [[1, 1, 0], [0, 1, 0], [0, 1, 0]])
        recall = per_class_recall(m)
        self.assertEqual(recall[0]['k'], 1)
        self.assertEqual(recall[0]['n'], 2)
        self.assertEqual(recall[2]['rate'], 0.0)
        self.assertEqual(accuracy([0, 0, 1, 2], [0, 1, 1, 1])['k'], 2)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1], [0], n_classes=2)
        with self.assertRaises(ValueError):
            confusion_matrix([0, 2], [0, 1], n_classes=2)

    def test_empty_class_has_no_recall(self):
        self.assertIsNone(per_class_recall([[1, 0], [0, 0]])[1])


# Stage 1's stored-input reference logits (class order of LABELS)
REF = np.array([-3.99716, -8.20419, -11.57974, -12.96913, 1.12562, 11.26372,
                -8.70967, -10.54471, -3.95239, -11.40661, -15.24524, -0.11397])


class TestClipTolerance(unittest.TestCase):
    def test_reproduces_stage1_derivation(self):
        # Stage 1: simulator deviation 1.087e-2 on "silence" -> atol 0.05
        sim = REF.copy()
        sim[10] += 0.01087
        t = clip_tolerance(sim, REF)
        self.assertEqual(t['atol'], 0.05)
        self.assertEqual(t['tolerance_scale_source'], 'simulator')
        self.assertTrue(t['simulator_top1_match'])
        self.assertTrue(t['atol_within_max_fraction_of_peak'])
        self.assertEqual(t['reference_elements_above_atol'], 12)
        self.assertAlmostEqual(t['reference_top1_margin'], 11.26372 - 1.12562)

    def test_fp16_floor_when_simulator_is_exact(self):
        t = clip_tolerance(REF, REF)  # half an fp16 ULP at |-15.25| = 2^-8 -> 4x -> 0.02
        self.assertEqual(t['tolerance_scale_source'], 'analytic_floor')
        self.assertEqual(t['atol'], 0.02)

    def test_records_instead_of_raising(self):
        ref = np.array([0.1, 0.09])
        t = clip_tolerance(np.array([0.0, 0.2]), ref)
        self.assertFalse(t['simulator_top1_match'])
        self.assertFalse(t['atol_within_max_fraction_of_peak'])

    def test_margin(self):
        self.assertAlmostEqual(top1_margin([1.0, 3.0, 2.5]), 0.5)


class TestContractL(unittest.TestCase):
    def test_pass_numeric_and_top1(self):
        r = contract_l(REF + 0.01, REF, 0.05)
        self.assertTrue(r['pass'])
        self.assertAlmostEqual(r['error_over_atol'], 0.2, places=3)

    def test_numeric_failure(self):
        out = REF.copy()
        out[0] += 0.06
        r = contract_l(out, REF, 0.05)
        self.assertFalse(r['pass'])
        self.assertFalse(r['numeric_ok'])
        self.assertTrue(r['top1_match'])

    def test_top1_swap_inside_atol_fails(self):
        ref = np.array([1.00, 0.98, -2.0])
        r = contract_l(np.array([0.98, 1.00, -2.0]), ref, 0.05)
        self.assertTrue(r['numeric_ok'])
        self.assertFalse(r['top1_match'])
        self.assertFalse(r['pass'])

    def test_non_finite_and_count(self):
        bad = REF.copy()
        bad[3] = np.nan
        self.assertFalse(contract_l(bad, REF, 0.05)['pass'])
        r = contract_l(REF[:11], REF, 0.05)
        self.assertFalse(r['pass'])
        self.assertIsNone(r['error_over_atol'])


class TestContractP(unittest.TestCase):
    P = np.array([0.9998, 1e-4, 1e-6, 9.9e-5])

    def test_fp16_rounded_output_passes(self):
        r = contract_p(self.P.astype(np.float16).astype(np.float64), self.P)
        self.assertTrue(r['pass'])
        self.assertTrue(r['elements_within_bound'])

    def test_min_normal_floor_passes(self):
        out = self.P.astype(np.float16).astype(np.float64)
        out[2] = FP16_MIN_NORMAL
        self.assertTrue(contract_p(out, self.P)['pass'])

    def test_element_violation(self):
        out = self.P.copy()
        out[0] -= 2e-3   # 2 fp16 ULPs below the peak
        r = contract_p(out, self.P)
        self.assertFalse(r['pass'])
        self.assertFalse(r['elements_within_bound'])

    def test_top1_only_failure(self):
        p = np.array([0.50002, 0.49998])
        r = contract_p(np.array([0.49998, 0.50002]), p)
        self.assertTrue(r['elements_within_bound'])
        self.assertFalse(r['pass'])

    def test_non_finite(self):
        r = contract_p(np.array([np.nan, 0.0, 0.0, 0.0]), self.P)
        self.assertFalse(r['pass'])
        self.assertFalse(r['elements_within_bound'])


class TestPerClip(unittest.TestCase):
    def test_clip_fails_if_any_call_fails_and_failures_are_classified(self):
        ref = np.array([[1.0, 0.0], [1.0, 0.99], [1.0, 0.0]])
        calls = np.array([ref, ref + np.array([[0.0, 0.0], [-0.02, 0.02], [0.0, 0.5]])])
        ev = per_clip(calls, lambda i, out: contract_l(out, ref[i], 0.05))
        self.assertEqual([e['pass'] for e in ev], [True, False, False])
        s = summarize_contract(ev, {'clips_reference_margin_within_2_atol': [1]}, 'error_over_atol')
        self.assertEqual(s['clips_pass']['k'], 1)
        self.assertEqual(s['failed_numeric'], [2])
        self.assertEqual(s['failed_top1_only'], [1])
        self.assertEqual(s['failed_top1_only_near_tie'], [1])
        self.assertAlmostEqual(s['max_error_over_atol']['max'], 10.0)


class TestSoftmaxPostHoc(unittest.TestCase):
    def test_bands_floor_modes_and_envelope(self):
        p = np.array([[0.9995, 0.0004, 1e-7, 1e-7],      # saturated: tiny classes floored
                      [0.7, 0.29999, 1e-5, 1e-6]])      # unsaturated: subnormal outputs
        out = p.astype(np.float16).astype(np.float64)
        out[0, 2:] = FP16_MIN_NORMAL
        out[1, 0] -= 0.01                                # 1.4% low: violates one ULP
        r = softmax_output_post_hoc(out, p, [0.05, 0.05])
        self.assertEqual(r['violating_elements'], 1)
        self.assertEqual(r['violations_by_reference_probability']['at_least_0.5']['violations'], 1)
        b = r['below_min_normal']
        self.assertEqual((b['clips_floored'], b['clips_subnormal'], b['clips_both']), (1, 1, 0))
        self.assertEqual((b['output_min_normal'], b['output_subnormal']), (2, 2))
        self.assertEqual(r['clips_within_contract_L_envelope'], 2)
        self.assertEqual(r['peak']['clips_output_below_reference'], 1)
        z = np.log(p)
        self.assertIn('vs_softmax_of_board_fp16_logits', softmax_output_post_hoc(out, p, [0.05, 0.05], z))


if __name__ == '__main__':
    unittest.main()
