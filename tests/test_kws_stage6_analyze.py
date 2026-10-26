"""KWS Stage 6 analysis (issue #3): the registered latency intervals, cluster
aggregation of residency, the ALSA-period manipulation check, one run read
from disk, and the prediction logic (every pass must hold; missing evidence
fails)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from kws_stage6_analyze import (ARM_CONFIG, cluster, evaluate, evaluate_w, latency_bounds_ms, pipeline_run,
                                sai_dma_check)


def delta(sleep_share=0.9, entries=100.0, npu_active=0.99, dma_count=30000, intr=500.0, vol=25.0):
    cpu = {f'cpu{i}': {'states': [{'name': 'WFI', 'share': 0.02, 'entries_per_s': 10.0},
                                  {'name': 'cpu-sleep', 'share': sleep_share, 'entries_per_s': entries}],
                       'idle_share': 0.02 + sleep_share, 'busy_share': 0.98 - sleep_share,
                       'entries_per_s': 10.0 + entries} for i in range(8)}
    return {'elapsed_s': 600.0, 'cpuidle': cpu,
            'cpufreq': {'policy4': {'khz': {'408000': {'delta': 50000, 'share': 0.8},
                                            '2208000': {'delta': 12500, 'share': 0.2}}, 'transitions': 1200}},
            'devfreq': {'dmc': {'hz': {'1320000000': {'delta': 1, 'share': 1.0}}}},
            'runtime_pm': {'27700000.npu': {'active_share': npu_active, 'status_a': 'active', 'status_b': 'active'}},
            'interrupts': {'14': {'desc': 'GICv2 77 Level rk_timer', 'count': 180000, 'per_s': 300.0},
                           '11': {'desc': 'GICv2 30 Level arch_timer', 'count': 60000, 'per_s': 100.0},
                           'IPI1': {'desc': 'Function call interrupts', 'count': 120000, 'per_s': 200.0},
                           '37': {'desc': 'GICv2 64 Level 2ab90000.dma-controller', 'count': dma_count,
                                  'per_s': dma_count / 600},
                           '38': {'desc': 'GICv2 65 Level 2ab90000.dma-controller', 'count': 4, 'per_s': 0.0}},
            'stat': {'ctxt': {'per_s': 2000.0}, 'intr': {'per_s': intr}},
            'process': {'77': {'main_thread': {'voluntary_ctxt_switches': {'per_s': vol}}}}}


class LatencyBounds(unittest.TestCase):
    def test_registered_intervals(self):
        self.assertEqual(latency_bounds_ms('A0'), (0.0, 20.0))
        self.assertEqual(latency_bounds_ms('B200'), (60.0, 170.0))
        self.assertEqual(latency_bounds_ms('B1000'), (460.0, 770.0))
        self.assertEqual(latency_bounds_ms('C200'), (60.0, 170.0))
        self.assertEqual(latency_bounds_ms('C1000'), (460.0, 770.0))

    def test_phase_locked_batch_median_is_inside(self):
        """C1000 with no queueing: window ends at k * 640 in a 16000-sample
        period wait (16000 - k * 640) / 16 ms, median 480 ms, inside [460, 770]."""
        waits = sorted((16000 - k * 640) / 16 for k in range(1, 26))
        lo, hi = latency_bounds_ms('C1000')
        self.assertTrue(lo <= waits[12] <= hi)
        self.assertEqual(waits[12], 480.0)


class Residency(unittest.TestCase):
    def test_cluster_means_and_sums(self):
        d = delta()
        d['cpuidle']['cpu4']['states'][1]['share'] = 0.5
        c = cluster(d, ('cpu4', 'cpu5', 'cpu6', 'cpu7'))
        self.assertAlmostEqual(c['state_share_mean']['cpu-sleep'], (0.5 + 0.9 * 3) / 4)
        self.assertEqual(c['idle_entries_per_s'], 4 * 110.0)
        self.assertIsNone(cluster(d, ('cpu9',)))

    def test_sai_dma_manipulation_check(self):
        from kws_stage6_analyze import irq_rates
        irq = irq_rates(delta(dma_count=30000))
        self.assertTrue(sai_dma_check(irq, 600 * 16000, 320)['ok'])        # 30000 periods of 20 ms
        self.assertFalse(sai_dma_check(irq, 600 * 16000, 3200)['ok'])      # a 200 ms period would fire 3000 times
        self.assertEqual(sai_dma_check(irq, 600 * 16000, 320)['line'], '37')


class OneRun(unittest.TestCase):
    def test_pipeline_run_from_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            meta = {'frames': 30000, 'windows': 14976, 'burst_ms': 1000.0, 'pipe_capacity_bytes': 1 << 20,
                    'capture_meta': {'alsa': {'period_size': 320, 'buffer_size': 3200},
                                     'counters': {'capture_clock_end': 9_600_000, 'adapter_gap_samples': 0,
                                                  'overrun_recoveries': 0, 'queue_overflow_events': 0,
                                                  'discontinuity_events': 0}},
                    'residency_delta': delta(dma_count=30000), 'git_commit': 'abc', 'git_dirty': False}
            (d / 'live_run.json').write_text(json.dumps(meta))
            rows = [{'sample_to_decision_us': v * 1000.0, 'acq_to_decision_us': v * 1000.0 - 1}
                    for v in range(400, 800)]
            (d / 'windows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            (d / 'recompute.json').write_text(json.dumps({'windows_online': 400, 'windows_offline': 400,
                                                          'logits_bit_identical': True, 'states_identical': True,
                                                          'decisions_identical': True, 'decisions': 0}))
            r = pipeline_run(d, 'B1000')
        self.assertTrue(r['integrity']['loss_free'])
        self.assertTrue(r['configuration']['configured_as_registered'])
        self.assertEqual(r['latency_ms']['sample_to_decision']['median'], 599.5)
        self.assertTrue(r['sai_dma']['ok'])
        self.assertEqual(r['evaluator_voluntary_ctxt_per_s'], 25.0)


def run(pass_, arm, med, sleep=0.95, npu=0.99, vol=25.0, dma=None, loss_free=True, identical=True, entries=100.0):
    period = ARM_CONFIG[arm][0]
    count = dma if dma is not None else 9_600_000 / period
    d = delta(sleep_share=sleep, npu_active=npu, dma_count=count, vol=vol, entries=entries)
    from kws_stage6_analyze import residency_metrics, irq_rates
    res = residency_metrics(d)
    return {'pass': pass_, 'arm': arm, 'configuration': {'configured_as_registered': True},
            'integrity': {'loss_free': loss_free, 'recompute': {'logits_bit_identical': identical,
                                                                'decisions_identical': True}},
            'latency_ms': {'sample_to_decision': {'median': med}}, 'residency': res,
            'evaluator_voluntary_ctxt_per_s': vol,
            'sai_dma': sai_dma_check(irq_rates(d), 9_600_000, period)}


def good_pass(p):
    return [run(p, 'A0', 4.0, sleep=0.954, npu=0.996, vol=75.0, entries=100.0),
            run(p, 'B200', 130.0, sleep=0.955, vol=30.0, entries=90.0),
            run(p, 'B1000', 600.0, sleep=0.957, npu=0.88, vol=25.0, entries=80.0),
            run(p, 'C200', 95.0, sleep=0.959, vol=30.0, entries=40.0),
            run(p, 'C1000', 520.0, sleep=0.96, npu=0.88, vol=26.0, entries=20.0)]


PREDICTIONS = ('P1_integrity', 'P2_latency', 'P3_evaluator_wakeups', 'P4_sai_dma_manipulation_check',
               'P5_a72_busy_share_unchanged', 'P6_a72_cpu_sleep_share_unchanged', 'P7_a72_idle_entries_fall',
               'P8_npu_runtime_pm')


class Predictions(unittest.TestCase):
    def test_all_pass(self):
        out = evaluate(good_pass(1) + good_pass(2), {})
        for k in PREDICTIONS:
            self.assertEqual(out[k]['result'], 'PASS', (k, out[k]))

    def test_a_prediction_must_hold_in_every_pass(self):
        runs = good_pass(1) + good_pass(2)
        runs[5 + 2] = run(2, 'B1000', 900.0, sleep=0.99, npu=0.88)          # pass 2 B1000 median out of range
        out = evaluate(runs, {})
        self.assertEqual(out['P2_latency']['result'], 'FAIL')
        self.assertTrue(out['P2_latency']['per_pass']['1']['pass'])
        self.assertFalse(out['P2_latency']['per_pass']['2']['detail']['B1000']['ok'])

    def test_failures_and_missing_evidence(self):
        runs = good_pass(1)
        runs[3] = run(1, 'C200', 95.0, sleep=0.959, identical=False, entries=40.0)
        runs[4] = run(1, 'C1000', 520.0, sleep=0.94, npu=0.88, entries=70.0)   # cpu-sleep -0.014; entries 0.7x
        out = evaluate(runs, {})
        self.assertEqual(out['P1_integrity']['per_pass']['1']['detail'], {'failing_arms': ['C200']})
        self.assertEqual(out['P6_a72_cpu_sleep_share_unchanged']['result'], 'FAIL')
        self.assertEqual(out['P5_a72_busy_share_unchanged']['result'], 'FAIL')    # busy share moved with it
        self.assertEqual(out['P7_a72_idle_entries_fall']['result'], 'FAIL')
        out = evaluate([r for r in good_pass(1) if r['arm'] != 'C1000'], {})
        self.assertEqual(out['P7_a72_idle_entries_fall']['result'], 'FAIL')
        self.assertIn('evidence missing', out['P7_a72_idle_entries_fall']['per_pass']['1']['detail'])

    def test_zero_baseline_fails_instead_of_raising(self):
        runs = good_pass(1)
        runs[0]['evaluator_voluntary_ctxt_per_s'] = 0.0                       # A0 recorded no wakeups
        out = evaluate(runs, {})
        self.assertEqual(out['P3_evaluator_wakeups']['result'], 'FAIL')
        self.assertIn('ZeroDivisionError', out['P3_evaluator_wakeups']['per_pass']['1']['detail'])


class W(unittest.TestCase):
    @staticmethod
    def invocation(fracs, sus_us=900.0, act_us=1100.0):
        gaps = ('0', '100', '1000', '5000')
        per_gap = {g: {'n': 10, 'suspended_before': int(f * 10)} for g, f in zip(gaps, fracs)}
        trials = [{'inference_us': sus_us, 'before': {'status': 'suspended'}}] * 3 + \
                 [{'inference_us': act_us, 'before': {'status': 'active'}}] * 3
        return {'per_gap': per_gap}, trials

    def test_threshold_and_resume_cost(self):
        out = evaluate_w({'w1': self.invocation((0, 0, 0.5, 1), sus_us=1500.0)})
        self.assertEqual(out['W1_suspend_threshold']['result'], 'PASS')
        self.assertEqual(out['W2_resume_cost']['result'], 'PASS')
        out = evaluate_w({'w1': self.invocation((0, 0.3, 0.2, 1))})            # not monotone
        self.assertEqual(out['W1_suspend_threshold']['result'], 'FAIL')
        self.assertEqual(out['W2_resume_cost']['result'], 'FAIL')              # suspended calls were faster
        self.assertEqual(evaluate_w({})['W1_suspend_threshold']['result'], 'FAIL')

    def test_malformed_summaries_fail_instead_of_raising(self):
        empty = ({'per_gap': {}}, [])                                         # no gaps, no trials
        zero_n = ({'per_gap': {'0': {'n': 0, 'suspended_before': 0}}}, [{'inference_us': 1.0, 'before': {}}])
        out = evaluate_w({'w1': empty, 'w2': zero_n})
        for key in ('W1_suspend_threshold', 'W2_resume_cost'):
            self.assertEqual(out[key]['result'], 'FAIL')
        self.assertIn('IndexError', out['W1_suspend_threshold']['per_invocation']['w1']['detail'])
        self.assertIn('ZeroDivisionError', out['W1_suspend_threshold']['per_invocation']['w2']['detail'])
        self.assertIn('KeyError', out['W2_resume_cost']['per_invocation']['w2']['detail'])


if __name__ == '__main__':
    unittest.main()
