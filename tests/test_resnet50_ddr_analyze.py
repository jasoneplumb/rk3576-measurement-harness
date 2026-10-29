"""Issue #41 analysis: the pin-held validity rule, the P1-P5 prediction logic
on synthetic runs whose answer is known, and the registered closing rule
(answered only when every run is valid and P1/P3 are decided)."""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

from resnet50_ddr_analyze import (DDR_HIGH_HZ, DDR_LOW_HZ, answered, cpu_governor_as_registered, ddr_pin_held,
                                  evaluate, high_ddr_share)
from resnet50_bimodality_analyze import bimodality, max_freq_share


def normal(n, mu_ms, sd_ms, seed):
    rng = random.Random(seed)
    return [rng.gauss(mu_ms, sd_ms) * 1000 for _ in range(n)]


def row(us, ddr=DDR_HIGH_HZ, ddr_after=None, cpu=5, khz=2208000):
    return {'inference_us': us, 'cpu_before': cpu, 'cpu_after': cpu, 'cpu_khz_before': khz,
            'ddr_hz_before': ddr, 'ddr_hz_after': ddr if ddr_after is None else ddr_after}


def arm(p, name, calls, ddr=DDR_HIGH_HZ, valid=True):
    rows = [row(c, ddr=ddr) for c in calls]
    return {'pass': p, 'arm': name, 'rows': rows, 'bimodality': bimodality(calls),
            'inference_us': {'median': sorted(calls)[len(calls) // 2]},
            'high_ddr_share': high_ddr_share(rows), 'max_freq_share': max_freq_share(rows, 'a72'),
            'integrity': {'valid': valid}}


def registered_runs(effect=True, reproduces=True):
    """Both passes of D1320/D2736/DO; the registered hypothesis holds unless
    weakened: effect=False makes D1320 as fast as D2736, reproduces=False
    leaves a >= 3 ms effect short of the 30 ms mode split."""
    low_mu = 33.5 if reproduces else 29.0
    if not effect:
        low_mu = 26.5
    runs = []
    for p in (1, 2):
        runs += [arm(p, 'D1320', normal(600, low_mu, 0.4, p), ddr=DDR_LOW_HZ),
                 arm(p, 'D2736', normal(600, 26.5, 0.4, 10 + p)),
                 arm(p, 'DO', normal(600, 26.5, 0.4, 20 + p))]
    return runs


class Validity(unittest.TestCase):
    def test_pin_held(self):
        self.assertTrue(ddr_pin_held([row(1, ddr=DDR_LOW_HZ)] * 5, DDR_LOW_HZ))
        self.assertFalse(ddr_pin_held([row(1, ddr=DDR_LOW_HZ), row(1)], DDR_LOW_HZ))
        # an excursion after the call also breaks the pin
        self.assertFalse(ddr_pin_held([row(1, ddr=DDR_LOW_HZ, ddr_after=DDR_HIGH_HZ)], DDR_LOW_HZ))
        self.assertFalse(ddr_pin_held([], DDR_LOW_HZ))
        self.assertIsNone(ddr_pin_held([row(1)], None))      # the control carries no pin constraint

    def test_cpu_governor(self):
        snap = {'policy0': {'governor': 'ondemand'}, 'policy4': {'governor': 'performance'}}
        self.assertTrue(cpu_governor_as_registered({'cpufreq_pre': snap, 'cpufreq_post': snap}))
        self.assertFalse(cpu_governor_as_registered(
            {'cpufreq_pre': snap, 'cpufreq_post': {'policy4': {'governor': 'ondemand'}}}))
        self.assertFalse(cpu_governor_as_registered({'cpufreq_pre': None, 'cpufreq_post': snap}))

    def test_high_ddr_share(self):
        self.assertEqual(high_ddr_share([row(1)] * 3 + [row(1, ddr=DDR_LOW_HZ)]), 0.75)
        self.assertIsNone(high_ddr_share([]))


class Predictions(unittest.TestCase):
    def results(self, runs):
        return {k: v['result'] for k, v in evaluate(runs).items()}

    def test_registered_hypothesis_holds(self):
        res = self.results(registered_runs())
        self.assertEqual(set(res.values()), {'PASS'}, res)

    def test_no_effect_fails_p1_and_p3(self):
        res = self.results(registered_runs(effect=False))
        self.assertEqual(res['P1_ddr_level_sets_call_time'], 'FAIL')
        self.assertEqual(res['P3_ddr_reproduces_the_modes'], 'FAIL')

    def test_effect_without_mode(self):
        res = self.results(registered_runs(reproduces=False))
        self.assertEqual(res['P1_ddr_level_sets_call_time'], 'FAIL')     # 2.5 ms < the 3 ms rule
        runs = registered_runs()
        for r in runs:                                       # a >= 3 ms effect that stays below the 30 ms split
            if r['arm'] == 'D1320':
                r.update(arm(r['pass'], 'D1320', normal(600, 29.0, 0.4, r['pass'] + 40), ddr=DDR_LOW_HZ))
            elif r['arm'] == 'D2736':
                r.update(arm(r['pass'], 'D2736', normal(600, 25.5, 0.4, r['pass'] + 50)))
        predictions = evaluate(runs)
        res = {k: v['result'] for k, v in predictions.items()}
        self.assertEqual(res['P1_ddr_level_sets_call_time'], 'PASS')     # 3.5 ms effect
        self.assertEqual(res['P3_ddr_reproduces_the_modes'], 'FAIL')     # 29 ms is short of the slow mode
        v = answered(predictions, all_runs_valid=True)
        self.assertTrue(v['answered'] and v['effect_without_mode'])
        self.assertFalse(v['ddr_second_route'])

    def test_p2_bimodal_pinned_arm_fails(self):
        runs = registered_runs()
        calls = normal(300, 26.5, 0.4, 50) + normal(300, 33.5, 0.4, 51)
        runs[0].update(arm(1, 'D1320', calls, ddr=DDR_LOW_HZ))
        self.assertEqual(self.results(runs)['P2_pinned_arms_unimodal'], 'FAIL')

    def test_p4_control_disturbed(self):
        runs = registered_runs()
        for r in runs:
            if r['arm'] == 'DO' and r['pass'] == 2:          # 10% of control calls at the low level
                for s in r['rows'][:60]:
                    s['ddr_hz_before'] = DDR_LOW_HZ
                r['high_ddr_share'] = high_ddr_share(r['rows'])
        self.assertEqual(self.results(runs)['P4_control_unchanged'], 'FAIL')

    def test_p5_cpu_dip_fails(self):
        runs = registered_runs()
        for s in runs[1]['rows'][:12]:                       # 2% of a D2736 arm below the maximum
            s['cpu_khz_before'] = 1008000
        runs[1]['max_freq_share'] = max_freq_share(runs[1]['rows'], 'a72')
        self.assertEqual(self.results(runs)['P5_cpu_at_max'], 'FAIL')

    def test_missing_arm_fails_not_raises(self):
        res = evaluate([arm(1, 'D1320', normal(600, 33.5, 0.4, 1), ddr=DDR_LOW_HZ)])
        self.assertEqual(res['P1_ddr_level_sets_call_time']['result'], 'FAIL')
        self.assertIn('evidence missing', res['P1_ddr_level_sets_call_time']['per_pass']['1']['detail'])


class ClosingRule(unittest.TestCase):
    def test_yes(self):
        v = answered(evaluate(registered_runs()), all_runs_valid=True)
        self.assertTrue(v['answered'] and v['ddr_second_route'])
        self.assertFalse(v['effect_without_mode'])

    def test_clean_no_is_still_answered(self):
        v = answered(evaluate(registered_runs(effect=False)), all_runs_valid=True)
        self.assertTrue(v['answered'])
        self.assertFalse(v['ddr_second_route'])

    def test_invalid_run_leaves_it_unanswered(self):
        v = answered(evaluate(registered_runs()), all_runs_valid=False)
        self.assertFalse(v['answered'])


if __name__ == '__main__':
    unittest.main()
