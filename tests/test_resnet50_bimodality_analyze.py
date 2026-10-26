"""Issue #24 analysis: the registered bimodality rule on distributions whose
answer is known, call residence from the per-call CPU, and the prediction
logic (every pass must hold; not-testable is neither pass nor fail)."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

from resnet50_bimodality_analyze import (DDR_HIGH_HZ, DDR_LOW_HZ, answered, bimodality, evaluate, max_freq_share,
                                         overall, p4_groups, p6_ddr_level, p7_cluster_and_ddr, residence,
                                         two_medians_split)


def normal(n, mu_ms, sd_ms, seed):
    rng = random.Random(seed)
    return [rng.gauss(mu_ms, sd_ms) * 1000 for _ in range(n)]


def row(us, cpu_before, cpu_after=None, khz=2208000, ddr=DDR_HIGH_HZ, iteration=100):
    return {'inference_us': us, 'cpu_before': cpu_before, 'iteration': iteration,
            'cpu_after': cpu_before if cpu_after is None else cpu_after, 'cpu_khz_before': khz,
            'ddr_hz_before': ddr}


class BimodalityRule(unittest.TestCase):
    def test_two_tight_modes(self):
        b = bimodality(normal(300, 26.5, 0.4, 1) + normal(300, 33.5, 0.4, 2))
        self.assertTrue(b['bimodal'])
        self.assertAlmostEqual(b['lo_fraction'], 0.5, delta=0.01)
        self.assertAlmostEqual(b['delta_us'], 7000, delta=300)

    def test_minor_mode_at_ten_percent(self):
        self.assertTrue(bimodality(normal(540, 26.5, 0.4, 3) + normal(60, 33.5, 0.4, 4))['bimodal'])

    def test_one_normal_mode(self):
        self.assertFalse(bimodality(normal(600, 27.0, 0.5, 5))['bimodal'])

    def test_wide_normal_is_not_bimodal(self):
        # wide enough that the split medians differ by > 3 ms; the valley test rejects it
        b = bimodality(normal(600, 30.0, 3.0, 6))
        self.assertGreaterEqual(b['delta_us'], 3000)
        self.assertFalse(b['bimodal'])

    def test_uniform_spread_is_not_bimodal(self):
        rng = random.Random(7)
        self.assertFalse(bimodality([rng.uniform(26, 34) * 1000 for _ in range(600)])['bimodal'])

    def test_rare_outliers_neither_create_nor_hide_modes(self):
        outliers = [400_000.0, 380_000.0, 120_000.0]
        self.assertFalse(bimodality(normal(600, 27.0, 0.5, 8) + outliers)['bimodal'])
        b = bimodality(normal(300, 26.5, 0.4, 9) + normal(300, 33.5, 0.4, 10) + outliers)
        self.assertTrue(b['bimodal'])
        self.assertAlmostEqual(b['lo_fraction'], 300 / 603, delta=0.01)   # split at the gap, not at the outliers

    def test_minimum_side(self):
        s = sorted([1.0] * 97 + [100.0] * 3)          # a 3% cluster cannot be a side
        self.assertEqual(two_medians_split(s), 95)
        self.assertIsNone(two_medians_split([1.0]))


class Residence(unittest.TestCase):
    def test_clusters(self):
        self.assertEqual(residence(row(1, 5)), 'a72')
        self.assertEqual(residence(row(1, 2)), 'a53')
        self.assertEqual(residence(row(1, 2, 6)), 'migrated')
        self.assertEqual(residence({'inference_us': 1}), 'unknown')

    def test_max_freq_share(self):
        rows = [row(1, 5), row(1, 5, khz=408000), row(1, 6), row(1, 7)]
        self.assertEqual(max_freq_share(rows, 'a72'), 0.75)


class Predictions(unittest.TestCase):
    def test_p4_cluster_groups(self):
        rows = [row(26_000, 5)] * 40 + [row(34_000, 1)] * 40 + [row(26_000, 1, 5)] * 5
        ok, detail = p4_groups(rows)
        self.assertTrue(ok)
        self.assertEqual(detail['a72']['n'], 40)
        rows_bad = [row(34_000, 5)] * 40
        self.assertFalse(p4_groups(rows_bad)[0])

    def test_p4_small_groups_not_testable(self):
        ok, detail = p4_groups([row(34_000, 5)] * 10 + [row(34_000, 1, 5)] * 100)
        self.assertIsNone(ok)
        self.assertFalse(detail['a72']['tested'])

    def test_overall(self):
        self.assertEqual(overall({'1': {'pass': True}, '2': {'pass': True}}), 'PASS')
        self.assertEqual(overall({'1': {'pass': True}, '2': {'pass': False}}), 'FAIL')
        self.assertEqual(overall({'1': {'pass': None}, '2': {'pass': True}}), 'NOT TESTABLE')
        self.assertEqual(overall({'1': {'pass': None}, '2': {'pass': False}}), 'FAIL')
        self.assertEqual(overall({}), 'FAIL')

    def arm(self, p, arm, calls, cpu, khz):
        rows = [row(c, cpu, khz=khz) for c in calls]
        return {'pass': p, 'arm': arm, 'rows': rows, 'bimodality': bimodality(calls),
                'inference_us': {'median': sorted(calls)[len(calls) // 2]},
                'max_freq_share': max_freq_share(rows, 'a72' if cpu >= 4 else 'a53')}

    def test_evaluate_registered_hypothesis_holds(self):
        runs = []
        for p in (1, 2):
            runs += [self.arm(p, 'A72', normal(600, 26.5, 0.4, p), 5, 2208000),
                     self.arm(p, 'A53', normal(600, 33.5, 0.4, 10 + p), 1, 2016000),
                     self.arm(p, 'U', normal(300, 26.5, 0.4, 20 + p) + normal(300, 33.5, 0.4, 30 + p), 5, 2208000)]
            for r in runs[-1]['rows'][300:]:
                r['cpu_before'] = r['cpu_after'] = 2      # the slow half ran on the A53
        predictions = evaluate(runs)
        res = {k: v['result'] for k, v in predictions.items()}
        self.assertEqual(res.pop('P6_ddr_level_sets_call_time'), 'NOT TESTABLE')   # one DDR level only
        self.assertEqual(set(res.values()), {'PASS'}, res)
        verdict = answered(predictions)
        self.assertTrue(verdict['cluster_only'] and verdict['cluster_and_ddr'] and verdict['answered'], verdict)

    def test_p6_low_ddr_slower_within_a_cluster(self):
        rows = ([row(33_500, 5, ddr=DDR_LOW_HZ)] * 15 + [row(26_500, 5)] * 100
                + [row(42_000, 1, ddr=DDR_LOW_HZ)] * 3)              # a53 group: too few low-level calls
        ok, detail = p6_ddr_level([{'arm': 'A72', 'rows': rows}])
        self.assertTrue(ok)
        self.assertTrue(detail['A72/a72']['tested'])
        self.assertFalse(detail['A72/a53']['tested'])
        flat = [row(26_500, 5, ddr=DDR_LOW_HZ)] * 15 + [row(26_500, 5)] * 100
        self.assertFalse(p6_ddr_level([{'arm': 'A72', 'rows': flat}])[0])
        self.assertIsNone(p6_ddr_level([{'arm': 'A72', 'rows': [row(26_500, 5)] * 100}])[0])

    def test_cold_start_calls_excluded(self):
        rows = [row(60_000, 5, ddr=DDR_LOW_HZ, iteration=i) for i in range(5)] + [row(26_500, 5)] * 40
        self.assertTrue(p7_cluster_and_ddr([{'arm': 'A72c', 'rows': rows}])[0])
        self.assertIsNone(p6_ddr_level([{'arm': 'A72c', 'rows': rows}])[0])     # the low-DDR calls were cold

    def test_p7_predicted_modes(self):
        rows = ([row(26_500, 5)] * 40 + [row(33_500, 5, ddr=DDR_LOW_HZ)] * 40 + [row(33_500, 1)] * 40
                + [row(42_000, 1, ddr=DDR_LOW_HZ)] * 40 + [row(28_000, 5, ddr=1968000000)] * 40)
        ok, detail = p7_cluster_and_ddr([{'arm': 'U', 'rows': rows}])
        self.assertTrue(ok)
        self.assertEqual(len(detail['groups']), 4)             # the 1968 MHz level carries no prediction
        self.assertAlmostEqual(detail['coverage'], 160 / 200)  # ... so its calls are not explained
        rows[0:40] = [row(33_500, 5)] * 40                     # A72 at the high level, but slow
        self.assertFalse(p7_cluster_and_ddr([{'arm': 'U', 'rows': rows}])[0])

    def test_evaluate_missing_arm_fails_not_raises(self):
        runs = [self.arm(1, 'A72', normal(600, 26.5, 0.4, 1), 5, 2208000)]
        res = evaluate(runs)
        self.assertEqual(res['P2_a53_unimodal']['result'], 'FAIL')
        self.assertIn('evidence missing', res['P2_a53_unimodal']['per_pass']['1']['detail'])


if __name__ == '__main__':
    unittest.main()
