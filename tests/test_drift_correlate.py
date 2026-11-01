"""Drift correlation study (issue #67): the self-check against #60's
registered report, the verdict rules, the session-time structural test, the
tail/body decomposition, and the untestable path.

Synthetic evidence only -- no hardware, no board, no #60 evidence files.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import drift_correlate as dc

ARMS = dc.ARMS
A72 = ('cpu4', 'cpu5', 'cpu6', 'cpu7')
# A synthetic session: per-arm (pass 1 power, pass 2 power) in W. C1000 moves
# most, so it must become u_repeat, as in the real session.
POWER = {'I0': (3.000, 3.010), 'A0': (3.300, 3.295),
         'B200': (3.280, 3.300), 'C200': (3.290, 3.296),
         'B1000': (3.282, 3.281), 'C1000': (3.283, 3.253)}
# Start of each window in session time, seconds (pass 1 then pass 2).
STARTS = {'I0': (0.0, 6000.0), 'A0': (800.0, 6800.0),
          'B200': (1600.0, 5400.0), 'C200': (2400.0, 7600.0),
          'B1000': (3200.0, 5000.0), 'C1000': (4000.0, 7800.0)}


def residency(elapsed_s=720.0, a72_khz=(('408000', 0.1),
                                        ('2208000', 0.9)),
              npu_active=0.99, irq_total=900.0, ctxt=1000.0,
              thermal_per_s=0.0, extra_irq=None):
    """One synthetic residency delta in the shape residency.py emits."""
    khz = {f: {'delta': int(sh * elapsed_s * 100), 'share': sh}
           for f, sh in a72_khz}
    irq = {'14': {'desc': 'GICv2 77 Level rk_timer', 'count': 1,
                  'per_s': 300.0},
           '22': {'desc': 'GICv2 155 Level rockchip_thermal', 'count': 1,
                  'per_s': thermal_per_s},
           '76': {'desc': 'GICv2 283 Level dw-mci', 'count': 1,
                  'per_s': 20.0},
           '57': {'desc': 'GICv2 292 Level xhci-hcd:usb3', 'count': 1,
                  'per_s': 11.5}}
    irq.update(extra_irq or {})
    states = [{'name': 'WFI', 'share': 0.005, 'entries_per_s': 9.0},
              {'name': 'cpu-sleep', 'share': 0.91, 'entries_per_s': 130.0}]
    return {
        'elapsed_s': elapsed_s,
        'cpuidle': {c: {'states': states, 'busy_share': 0.08,
                        'entries_per_s': 140.0} for c in A72},
        'cpufreq': {'policy0': {'governor': 'ondemand', 'khz': khz,
                                'transitions': 600},
                    'policy4': {'governor': 'ondemand', 'khz': khz,
                                'transitions': 600}},
        'devfreq': {'27700000.npu': {'hz': {'950000000': {'delta': 1,
                                                          'share': 1.0}},
                                     'transitions': 0},
                    '27800000.gpu': {'hz': {'300000000': {'delta': 1,
                                                          'share': 1.0}},
                                     'transitions': 0},
                    '27d00000.vop': {'hz': {'702000000': {'delta': 1,
                                                          'share': 1.0}},
                                     'transitions': 0},
                    'dmc': {'hz': {'1320000000': {'delta': 1, 'share': 1.0}},
                            'transitions': 0}},
        'runtime_pm': {'27700000.npu': {'active_share': npu_active}},
        'interrupts': irq,
        'stat': {'ctxt': {'per_s': ctxt}, 'intr': {'per_s': irq_total},
                 'processes': {'per_s': 2.0}},
        'process': {},
    }


def stats(power_w, ge_4_0=0.002, ge_3_5=0.05, p100=4.4):
    return {'n': 15000, 'p0': power_w - 0.3, 'p5': power_w - 0.15,
            'p50': power_w, 'p95': power_w + 0.2, 'p99': power_w + 0.3,
            'p100': p100, 'ge_3_5_frac': ge_3_5, 'ge_4_0_frac': ge_4_0}


class Session:
    """Builds a synthetic evidence directory the script can read."""

    def __init__(self, root, power=None, starts=None, per_window=None,
                 registered_diff=None, registered_u_repeat=None,
                 invalid=(), duplicates=None):
        self.root = Path(root)
        self.invalid = set(invalid)
        self.duplicates = duplicates or {}
        self.power = power or POWER
        self.starts = starts or STARTS
        # per_window: (arm, pass) -> dict of kwargs for residency()/stats()
        self.per_window = per_window or {}
        self.registered_diff = registered_diff or {}
        self.registered_u_repeat = registered_u_repeat
        self.write()

    def write(self):
        windows, arms, desc = [], {}, {}
        for arm in ARMS:
            p1, p2 = self.power[arm]
            diff = self.registered_diff.get(arm, p1 - p2)
            arms[arm] = {'windows': 2, 'valid_windows': 2,
                         'mean_power_w': (p1 + p2) / 2, 'u_w': 0.0017,
                         'per_pass_w': {'1': p1, '2': p2},
                         'pass_diff_w': diff}
            for pass_n, power_w in ((1, p1), (2, p2)):
                kw = dict(self.per_window.get((arm, pass_n), {}))
                st = stats(power_w, **{k: kw.pop(k) for k
                                       in ('ge_4_0', 'ge_3_5', 'p100')
                                       if k in kw})
                desc[f'{arm}_p{pass_n}'] = st
                row = {
                    'arm': arm, 'pass': pass_n, 'window_s': 600.5,
                    'mean_power_w': power_w, 'u_w': 0.0017,
                    'packets': 15000, 'coverage': 0.9999,
                    'marks_monotonic_s': [self.starts[arm][pass_n - 1],
                                          self.starts[arm][pass_n - 1]
                                          + 600.5],
                    'integrity': {'valid': (arm, pass_n) not in self.invalid}}
                windows.append(row)
                for power_w2 in self.duplicates.get((arm, pass_n), ()):
                    windows.append({**row, 'mean_power_w': power_w2})
                run = self.root / 'runs' / f'p{pass_n}_{arm}'
                run.mkdir(parents=True, exist_ok=True)
                delta = residency(**kw)
                if arm == dc.ARMS[0]:
                    (run / 'residency_delta.json').write_text(
                        json.dumps(delta))
                else:
                    (run / 'live_run.json').write_text(
                        json.dumps({'residency_delta': delta}))
        u_repeat = self.registered_u_repeat
        if u_repeat is None:
            u_repeat = max(abs(a['pass_diff_w']) for a in arms.values())
        (self.root / 'report.json').write_text(json.dumps({
            'windows': windows, 'arms': arms,
            'repeatability': {'u_repeat_w': u_repeat, 'per_arm_w': {}}}))
        (self.root / 'descriptive_stats.json').write_text(json.dumps(desc))
        (self.root / 'marks.jsonl').write_text(json.dumps({
            'label': 's6e_p1_I0_start', 'monotonic_s': 0.0,
            'cpufreq': {'policy0': {'governor': 'ondemand'},
                        'policy4': {'governor': 'ondemand'}}}) + '\n')

    def run(self):
        out = self.root / 'drift.json'
        return dc.build(self.root, out)


def build(**kwargs):
    with tempfile.TemporaryDirectory() as d:
        return Session(d, **kwargs).run()


class SelfCheckTest(unittest.TestCase):
    """The script must reproduce the registered report, not restate it."""

    def test_reproduces_registered_pass_diffs_and_u_repeat(self):
        out = build()
        sc = out['self_check']
        self.assertTrue(sc['passes'])
        self.assertEqual(sc['n_windows'], 12)
        self.assertEqual(sc['n_pairs'], 6)
        # C1000 moves 30 mW, the largest, so it sets u_repeat.
        self.assertEqual(sc['u_repeat_from_arm'], 'C1000')
        self.assertAlmostEqual(sc['recomputed_u_repeat_w'], 0.030, places=9)
        self.assertAlmostEqual(sc['registered_u_repeat_w'], 0.030, places=9)
        self.assertTrue(sc['u_repeat_agrees'])

    def test_sign_convention_is_pass_2_minus_pass_1(self):
        out = build()
        # report.json stores pass 1 - pass 2; the study reports the negation.
        self.assertAlmostEqual(out['pairs']['C1000']['d_power_w'],
                               -0.030, places=9)
        self.assertAlmostEqual(
            out['self_check']['per_arm']['C1000']['registered_d_power_w'],
            -0.030, places=9)

    def test_disagreeing_registered_diff_fails_the_self_check(self):
        out = build(registered_diff={'A0': 0.5})
        sc = out['self_check']
        self.assertFalse(sc['passes'])
        self.assertFalse(sc['per_arm']['A0']['agrees'])
        self.assertTrue(sc['per_arm']['C1000']['agrees'])

    def test_disagreeing_registered_u_repeat_fails_the_self_check(self):
        out = build(registered_u_repeat=0.099)
        self.assertFalse(out['self_check']['u_repeat_agrees'])
        self.assertFalse(out['self_check']['passes'])


class WindowSelectionTest(unittest.TestCase):
    """The study must use the windows the registered report used."""

    def test_invalid_window_is_excluded_and_loses_its_pair(self):
        out = build(invalid=[('B200', 2)])
        self.assertNotIn('B200', out['pairs'])
        self.assertEqual(out['self_check']['n_pairs'], 5)
        self.assertIsNone(
            out['self_check']['per_arm']['B200']['recomputed_d_power_w'])
        self.assertFalse(out['self_check']['per_arm']['B200']['agrees'])
        # Every covariate now has one fewer pair, and says so.
        self.assertEqual(out['covariates']['irq_total_per_s']['n_pairs'], 5)
        self.assertEqual(out['covariates']['irq_total_per_s']['n_windows'],
                         11)

    def test_duplicate_window_is_refused_not_silently_resolved(self):
        with self.assertRaises(ValueError) as e:
            build(duplicates={('A0', 1): (3.9,)})
        self.assertIn('A0', str(e.exception))

    def test_valid_windows_keeps_only_the_valid_rows(self):
        report = {'windows': [
            {'arm': 'A0', 'pass': 1, 'integrity': {'valid': True}},
            {'arm': 'A0', 'pass': 2, 'integrity': {'valid': False}},
            {'arm': 'I0', 'pass': 1}]}
        kept = dc.valid_windows(report)
        self.assertEqual([(w['arm'], w['pass']) for w in kept], [('A0', 1)])


class RollupTest(unittest.TestCase):
    """A candidate is retired only when everything it names was tested."""

    def test_untestable_member_blocks_elimination(self):
        self.assertEqual(dc.rollup(['ELIMINATED', 'UNTESTABLE']),
                         'UNTESTABLE')
        self.assertEqual(dc.rollup(['UNTESTABLE']), 'UNTESTABLE')
        self.assertEqual(dc.rollup([]), 'UNTESTABLE')

    def test_surviving_member_outranks_everything(self):
        self.assertEqual(
            dc.rollup(['ELIMINATED', 'UNTESTABLE', 'SURVIVES']), 'SURVIVES')

    def test_all_eliminated_eliminates(self):
        self.assertEqual(dc.rollup(['ELIMINATED', 'ELIMINATED']),
                         'ELIMINATED')

    def test_thermal_group_cannot_be_eliminated_by_its_proxy_alone(self):
        """2 of 3 thermal covariates were never recorded, so even a proxy
        that holds perfectly still must leave the candidate standing."""
        out = build()   # synthetic session: the trip interrupt never fires
        thermal = out['candidate_verdicts']['4_thermal']
        self.assertEqual(out['covariates']['thermal_irq_per_s']['verdict'],
                         'ELIMINATED')
        self.assertEqual(thermal['verdict'], 'UNTESTABLE')
        self.assertIn('untestable', thermal['note'])


class CovariateVerdictTest(unittest.TestCase):
    """The three verdicts, and the rule that assigns them."""

    def test_unvarying_covariate_is_eliminated(self):
        out = build()
        for name in ('npu_devfreq_mean_mhz', 'gpu_devfreq_mean_mhz',
                     'vop_devfreq_mean_mhz', 'dmc_mean_mhz'):
            cov = out['covariates'][name]
            self.assertEqual(cov['verdict'], 'ELIMINATED', name)
            self.assertEqual(cov['max_abs_pass_delta'], 0.0, name)
            self.assertIn('cannot account', cov['why'])

    def test_covariate_that_tracks_power_survives_with_full_agreement(self):
        # irq_total_per_s made to move with power in all six arms.
        per_window = {(arm, p): {'irq_total': 900.0 + 1e4 * POWER[arm][p - 1]}
                      for arm in ARMS for p in (1, 2)}
        cov = build(per_window=per_window)['covariates']['irq_total_per_s']
        self.assertEqual(cov['verdict'], 'SURVIVES')
        self.assertEqual(cov['sign_agreement_with_d_power'],
                         {'agree': 6, 'n': 6})
        self.assertAlmostEqual(cov['spearman_with_d_power'], 1.0, places=9)
        self.assertEqual(cov['n_pairs'], 6)

    def test_covariate_that_opposes_power_also_survives(self):
        """A verdict never depends on the correlation: at n = 6 pairs the
        study has no power to eliminate on sign agreement alone."""
        per_window = {(arm, p): {'ctxt': 1000.0 - 1e4 * POWER[arm][p - 1]}
                      for arm in ARMS for p in (1, 2)}
        cov = build(per_window=per_window)['covariates']['ctxt_per_s']
        self.assertEqual(cov['verdict'], 'SURVIVES')
        self.assertEqual(cov['sign_agreement_with_d_power'],
                         {'agree': 0, 'n': 6})
        self.assertAlmostEqual(cov['spearman_with_d_power'], -1.0, places=9)

    def test_covariate_unrelated_to_power_survives_without_agreement(self):
        # One arm moves, the rest do not: varies, but tracks nothing.
        cov = build(per_window={('B200', 2): {'ctxt': 2000.0}}
                    )['covariates']['ctxt_per_s']
        self.assertEqual(cov['verdict'], 'SURVIVES')
        self.assertEqual(cov['sign_agreement_with_d_power']['n'], 1)

    def test_only_the_three_registered_verdicts_are_ever_emitted(self):
        out = build()
        allowed = {'ELIMINATED', 'SURVIVES', 'UNTESTABLE'}
        self.assertTrue({c['verdict'] for c in out['covariates'].values()}
                        <= allowed)
        self.assertTrue({v['verdict'] for v
                         in out['candidate_verdicts'].values()} <= allowed)


class UntestableTest(unittest.TestCase):
    def test_every_missing_covariate_is_untestable_with_a_reason(self):
        out = build()
        for name, why in dc.MISSING_COVARIATES.items():
            cov = out['covariates'][name]
            self.assertEqual(cov['verdict'], 'UNTESTABLE', name)
            self.assertEqual(cov['n_pairs'], 0, name)
            self.assertEqual(cov['why'], why)
        self.assertEqual(out['missing_covariates'], dc.MISSING_COVARIATES)

    def test_every_missing_covariate_belongs_to_a_candidate_group(self):
        """A MISSING_COVARIATES entry that no group lists would be invisible
        to rollup(), so its candidate could be retired on a proxy alone."""
        grouped = {c for members in dc.CANDIDATES.values() for c in members}
        self.assertTrue(set(dc.MISSING_COVARIATES) <= grouped,
                        set(dc.MISSING_COVARIATES) - grouped)

    def test_spikes_cannot_be_eliminated_while_the_trigger_is_unrecorded(self):
        # Both power-derived fractions held still in every pair...
        per_window = {(arm, p): {'ge_4_0': 0.002, 'ge_3_5': 0.05}
                      for arm in ARMS for p in (1, 2)}
        out = build(per_window=per_window)
        for name in ('ge_4_0_frac', 'ge_3_5_frac'):
            self.assertEqual(out['covariates'][name]['verdict'],
                             'ELIMINATED', name)
        # ...but the excursions' own timing was never recorded, so the
        # candidate stands.
        self.assertEqual(out['candidate_verdicts']['2_spikes']['verdict'],
                         'UNTESTABLE')

    def test_wifi_candidate_rolls_up_untestable(self):
        self.assertEqual(
            build()['candidate_verdicts']['5_wifi']['verdict'], 'UNTESTABLE')

    def test_absent_counter_is_untestable_not_zero(self):
        """A covariate the snapshot never carried must not be invented as a
        zero: it has no pairs and no verdict beyond UNTESTABLE."""
        study = dc.covariate_study(
            {('A0', 1): {'covariates': {}}, ('A0', 2): {'covariates': {}}},
            {'A0': {'d_power_w': 0.01}}, 'never_recorded')
        self.assertEqual(study['verdict'], 'UNTESTABLE')
        self.assertEqual(study['n_pairs'], 0)
        self.assertIsNone(study['max_abs_pass_delta'])

    def test_every_candidate_group_has_a_note(self):
        for group, v in build()['candidate_verdicts'].items():
            self.assertIn(group, dc.CANDIDATE_NOTES)
            self.assertTrue(v['note'])


class SessionTimeTest(unittest.TestCase):
    def test_matched_gaps_moving_oppositely_refute_the_monotone_model(self):
        out = build()
        t = out['session_time_test']
        self.assertTrue(t['monotone_model_refuted'])
        self.assertTrue(any(m['opposite_sign'] for m in t['matched_pairs']))
        self.assertEqual(out['candidate_verdicts']['3_session_time']
                         ['verdict'], 'ELIMINATED')
        self.assertEqual(out['covariates']['window_start_s']['verdict'],
                         'ELIMINATED')
        self.assertIn('monotone', out['covariates']['window_start_s']['why'])

    def test_matched_gaps_agreeing_leave_the_model_standing(self):
        # Every arm's later pass reads higher, and the two matched-gap arms
        # agree, so nothing refutes a monotone drift.
        power = {arm: (p1, p1 + 0.005 * (i + 1))
                 for i, (arm, (p1, _)) in enumerate(POWER.items())}
        out = build(power=power)
        self.assertFalse(out['session_time_test']
                         ['monotone_model_refuted'])
        self.assertEqual(out['candidate_verdicts']['3_session_time']
                         ['verdict'], 'SURVIVES')
        self.assertEqual(out['covariates']['window_start_s']['verdict'],
                         'SURVIVES')

    def test_matched_pairs_respect_the_registered_tolerance(self):
        pairs = {'X': {'gap_s': 1000.0, 'd_power_w': 0.01},
                 'Y': {'gap_s': 1000.0 + dc.MATCHED_GAP_TOL_S / 2,
                       'd_power_w': -0.01},
                 'Z': {'gap_s': 1000.0 + 10 * dc.MATCHED_GAP_TOL_S,
                       'd_power_w': -0.02}}
        t = dc.monotone_session_time(pairs)
        self.assertEqual([m['arms'] for m in t['matched_pairs']],
                         [['X', 'Y']])
        self.assertTrue(t['monotone_model_refuted'])
        self.assertEqual(t['n_higher_in_later_pass'], 1)


class TailDecompositionTest(unittest.TestCase):
    def test_bounds_split_the_power_change_and_add_back_to_it(self):
        t = dc.tail_bounds(stats(3.28, ge_4_0=0.0235, p100=4.62),
                           stats(3.25, ge_4_0=0.0099, p100=4.45), -0.030)
        self.assertLess(t['d_tail_term_w'][0], t['d_tail_term_w'][1])
        # The tail and body bounds are complementary by construction.
        self.assertAlmostEqual(t['d_tail_term_w'][0] + t['d_body_term_w'][1],
                               -0.030, places=12)
        self.assertAlmostEqual(t['d_tail_term_w'][1] + t['d_body_term_w'][0],
                               -0.030, places=12)
        # A tail that thins by 1.4 pp moves the window mean by more than the
        # 30 mW total, so the rest of the distribution moved the other way.
        self.assertLess(t['d_tail_term_w'][1], -0.030)
        self.assertGreater(t['d_body_term_w'][0], 0.0)

    def test_unchanged_tail_leaves_the_change_in_the_body(self):
        t = dc.tail_bounds(stats(3.0, ge_4_0=0.0, p100=3.9),
                           stats(3.02, ge_4_0=0.0, p100=3.9), 0.020)
        self.assertEqual(t['d_tail_term_w'], [0.0, 0.0])
        self.assertEqual(t['d_body_term_w'], [0.020, 0.020])

    def test_every_pair_reports_a_decomposition_with_its_packet_counts(self):
        for arm, p in build()['pairs'].items():
            self.assertEqual(p['tail']['n_packets'], [15000, 15000], arm)
            self.assertAlmostEqual(p['tail']['d_power_w'], p['d_power_w'])


class ReportDisciplineTest(unittest.TestCase):
    def test_comparisons_made_is_counted_and_reported(self):
        out = build()
        testable = [c for c in out['covariates']
                    if out['covariates'][c]['n_pairs'] > 0]
        self.assertEqual(out['comparisons_made'], 2 * len(testable) + 2)
        self.assertGreater(out['comparisons_made'], 1)

    def test_no_cause_note_states_the_n(self):
        out = build()
        self.assertIn('12 windows', out['no_cause_note'])
        self.assertIn('cannot', out['no_cause_note'])

    def test_power_keeps_its_boundary_3_label(self):
        labels = build()['labels']
        self.assertIn('boundary 3', labels['mean_power_w'])
        self.assertIn('NOT measured', labels['covariates'])

    def test_counter_interval_is_disclosed_as_wider_than_the_window(self):
        note = build()['interval_note']
        self.assertEqual(note['power_window_s'], [600.5, 600.5])
        self.assertEqual(note['counters_elapsed_s'], [720.0, 720.0])
        self.assertIn('wider', note['note'])

    def test_governors_recorded_at_marks_are_reported(self):
        self.assertEqual(build()['governors_recorded_at_marks'],
                         ['policy0:ondemand', 'policy4:ondemand'])


class PureHelperTest(unittest.TestCase):
    def test_share_weighted_mean(self):
        table = {'400000': {'share': 0.5}, '800000': {'share': 0.5}}
        self.assertAlmostEqual(dc.share_weighted_mean(table), 600000.0)
        self.assertAlmostEqual(dc.share_weighted_mean(table, scale=1e3),
                               600.0)
        self.assertIsNone(dc.share_weighted_mean({}))
        self.assertIsNone(dc.share_weighted_mean(None))

    def test_absent_counts_stay_none_and_never_become_zero(self):
        self.assertIsNone(dc.none_or_float(None))
        self.assertEqual(dc.none_or_float(7), 7.0)
        self.assertIsNone(dc.per_s(None, 600.0))
        self.assertIsNone(dc.per_s(600, 0))
        self.assertAlmostEqual(dc.per_s(600, 300.0), 2.0)

    def test_missing_policy_records_report_untestable_not_eliminated(self):
        """A snapshot without the cpufreq/devfreq records must leave those
        covariates UNTESTABLE: a fabricated zero would read as ELIMINATED,
        which is the failure mode rollup() exists to prevent."""
        delta = residency()
        delta['cpufreq'] = {}
        delta['devfreq'] = {}
        delta['runtime_pm'] = {}
        cov = dc.covariates(delta, stats(3.3))
        for name in ('a72_transitions_per_s', 'a53_transitions_per_s',
                     'dmc_transitions', 'a72_mean_khz', 'dmc_mean_mhz',
                     'npu_devfreq_mean_mhz', 'npu_active_share'):
            self.assertIsNone(cov[name], name)
        study = dc.covariate_study(
            {('A0', 1): {'covariates': cov}, ('A0', 2): {'covariates': cov}},
            {'A0': {'d_power_w': 0.01}}, 'dmc_transitions')
        self.assertEqual(study['verdict'], 'UNTESTABLE')

    def test_irq_rate_sums_matching_descriptors_and_zero_otherwise(self):
        irq = {'1': {'desc': 'Level dw-mci', 'per_s': 2.0},
               '2': {'desc': 'Level dw-mci-2', 'per_s': 3.0},
               '3': {'desc': 'Level rk_timer', 'per_s': 9.0}}
        self.assertAlmostEqual(dc.irq_rate(irq, 'dw-mci'), 5.0)
        self.assertEqual(dc.irq_rate(irq, 'rockchip_thermal'), 0.0)

    def test_cluster_shares_averages_cores_and_sums_entries(self):
        row = {'states': [{'name': 'cpu-sleep', 'share': 0.9,
                           'entries_per_s': 100.0}],
               'busy_share': 0.1, 'entries_per_s': 100.0}
        c = dc.cluster_shares({'cpu4': row, 'cpu5': row}, A72)
        self.assertAlmostEqual(c['busy_share'], 0.1)
        self.assertAlmostEqual(c['state_share']['cpu-sleep'], 0.9)
        self.assertAlmostEqual(c['entries_per_s'], 200.0)
        self.assertIsNone(dc.cluster_shares({}, A72))

    def test_spearman_and_ranks(self):
        self.assertEqual(dc.ranks([10.0, 30.0, 20.0]), [1.0, 3.0, 2.0])
        self.assertEqual(dc.ranks([5.0, 5.0, 9.0]), [1.5, 1.5, 3.0])
        self.assertAlmostEqual(dc.spearman([1, 2, 3], [2, 4, 9]), 1.0)
        self.assertAlmostEqual(dc.spearman([1, 2, 3], [9, 4, 2]), -1.0)
        self.assertIsNone(dc.spearman([1, 2], [1, 2]))
        self.assertIsNone(dc.spearman([1, 1, 1], [1, 2, 3]))

    def test_sign_agreement_ignores_zero_deltas(self):
        self.assertEqual(dc.sign_agreement([1.0, -1.0, 0.0], [2.0, 2.0, 2.0]),
                         {'agree': 1, 'n': 2})

    def test_interval_mw_never_prints_negative_zero(self):
        self.assertEqual(dc.interval_mw([-1e-9, 0.0282]), '[0.0, 28.2]')


if __name__ == '__main__':
    unittest.main()
