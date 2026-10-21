"""Analysis and vendor-output handling for the process-level experiment
(issue #18) must be correct pure functions of the recorded events — they
carry the experiment's conclusions."""
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

from process_parallel_experiment import (ARMS, VENDOR_MASK, analyze, execution_metrics,
                                         parse_vendor_output, percentile, run_vendor_execution)

S = 1_000_000_000


def ev(proc, t1, t0=None, arm='p1_core0', repeat=0, correct=True, **kw):
    r = {'arm': arm, 'repeat': repeat, 'proc_id': proc, 'seq': 0, 't_complete_ns': t1, **kw}
    if t0 is not None:
        r.update(t_submit_ns=t0, latency_us=(t1 - t0) / 1000, correct=correct)
    return r


class TestVendorParsing(unittest.TestCase):
    LINES = [(1, 'rknn_api/rknnrt version: 2.3.2'), (2, 'Warmup ...'),
             (3, '   0: Elapse Time = 0.10ms, FPS = 10000.00'),
             (4, 'Begin perf ...'),
             (5, '   0: Elapse Time = 0.07ms, FPS = 14285.71'),
             (6, '   1: Elapse Time = 0.08ms, FPS = 12500.00'),
             (7, ''), (8, 'Avg Time 0.07ms, Avg FPS = 13333.333')]

    def test_warmup_excluded_and_avg_parsed(self):
        t_begin, measured, avg = parse_vendor_output(self.LINES)
        self.assertEqual(t_begin, 4)
        self.assertEqual([m['t_complete_ns'] for m in measured], [5, 6])
        self.assertEqual([m['vendor_elapsed_ms'] for m in measured], [0.07, 0.08])
        self.assertEqual(avg, {'avg_ms': 0.07, 'avg_fps': 13333.333})

    def test_no_begin_marker_means_no_measured_lines(self):
        t_begin, measured, _ = parse_vendor_output(self.LINES[:3])
        self.assertIsNone(t_begin)
        self.assertEqual(measured, [])

    def test_mask_mapping_matches_rknn_api(self):
        self.assertEqual(VENDOR_MASK, {'0': 1, '1': 2})


class TestExecutionMetrics(unittest.TestCase):
    def test_single_vendor_process(self):
        rows = [ev('a', S // 2, vendor_elapsed_ms=1.0), ev('a', S, vendor_elapsed_ms=3.0)]
        m = execution_metrics(rows, {'a': 0})
        self.assertAlmostEqual(m['all_active_throughput_rps'], 2.0)
        self.assertAlmostEqual(m['union_throughput_rps'], 2.0)
        self.assertAlmostEqual(m['all_active_fraction_of_union'], 1.0)
        self.assertEqual(m['per_process']['a']['vendor_self_reported_rknn_run_ms']['mean'], 2.0)
        self.assertIsNone(m['fairness'])

    def test_staggered_processes_use_all_active_window(self):
        # a measures [0, 2s], b measures [1s, 3s]; all-active window is [1s, 2s]
        rows = [ev('a', t) for t in (S // 2, S, 3 * S // 2, 2 * S)] + \
               [ev('b', t) for t in (3 * S // 2, 2 * S, 5 * S // 2, 3 * S)]
        m = execution_metrics(rows, {'a': 0, 'b': S})
        self.assertAlmostEqual(m['all_active_window_s'], 1.0)
        # completions in (1s, 2s]: a@1.5,a@2, b@1.5,b@2
        self.assertAlmostEqual(m['all_active_throughput_rps'], 4.0)
        self.assertAlmostEqual(m['union_throughput_rps'], 8 / 3)
        self.assertAlmostEqual(m['all_active_fraction_of_union'], 1 / 3)
        self.assertAlmostEqual(m['fairness'], 1.0)

    def test_disjoint_processes_have_no_all_active_throughput(self):
        rows = [ev('a', S), ev('b', 3 * S)]
        m = execution_metrics(rows, {'a': 0, 'b': 2 * S})
        self.assertEqual(m['all_active_window_s'], 0)
        self.assertIsNone(m['all_active_throughput_rps'])

    def test_python_rows_window_from_first_submit_and_invalid_excluded(self):
        rows = [ev('a', S // 2, t0=0), ev('a', S, t0=S // 2),
                ev('a', S, t0=S // 2, correct=False)]
        m = execution_metrics(rows, {'a': None})
        self.assertAlmostEqual(m['all_active_throughput_rps'], 2.0)
        self.assertFalse(m['all_correct'])
        self.assertEqual(m['per_process']['a']['host_latency_us']['count'], 3)

    def test_unrecorded_process_rejected(self):
        with self.assertRaises(ValueError):
            execution_metrics([ev('a', S), ev('b', S)], {'a': 0})


class TestAnalyze(unittest.TestCase):
    def build(self, rates):
        """rates: {arm: [per-repeat aggregate rps]}; each process completes
        rps/n requests at evenly spaced times over 1 s."""
        events, executions = [], []
        for arm, reps in rates.items():
            procs = [f'proc{i}' for i in range(len(ARMS[arm]))]
            for rep, rps in enumerate(reps):
                k = int(rps / len(procs))
                for p in procs:
                    events += [ev(p, (j + 1) * S // k, arm=arm, repeat=rep) for j in range(k)]
                executions.append({'arm': arm, 'repeat': rep,
                                   'processes': [{'proc_id': p, 't_begin_ns': 0} for p in procs]})
        return events, executions

    def test_separate_vs_control_finding(self):
        events, executions = self.build({'p1_core0': [100, 100, 100],
                                         'p2_core0_core1': [180, 190, 200],
                                         'p2_core0_core0_control': [100, 110, 120]})
        a = analyze(events, executions, {'engine': 'vendor', 'arms': list(ARMS)})
        c = a['comparisons']
        self.assertAlmostEqual(c['scaling_2proc_separate_cores_vs_1proc'], 1.9)
        self.assertAlmostEqual(c['scaling_2proc_same_core_control_vs_1proc'], 1.1)
        self.assertAlmostEqual(c['separate_cores_vs_same_core_control'], 190 / 110)
        self.assertFalse(c['separate_vs_control_per_repeat_ranges_overlap'])
        self.assertAlmostEqual(c['separate_min_vs_control_max'], 180 / 120)
        self.assertIn('host-observed', a['evidence_strength'])

    def test_overlapping_ranges_flagged(self):
        events, executions = self.build({'p1_core0': [100],
                                         'p2_core0_core1': [110, 130],
                                         'p2_core0_core0_control': [120, 140]})
        c = analyze(events, executions, {'engine': 'python', 'arms': list(ARMS)})['comparisons']
        self.assertTrue(c['separate_vs_control_per_repeat_ranges_overlap'])

    def test_arm_matrix_matches_issue(self):
        self.assertEqual(ARMS, {'p1_core0': ['0'], 'p2_core0_core1': ['0', '1'],
                                'p2_core0_core0_control': ['0', '0']})

    def test_percentile_matches_linear_interpolation(self):
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(percentile([5], 95), 5)
        self.assertAlmostEqual(percentile(list(range(101)), 95), 95)


FAKE = """#!/bin/sh
echo "rknn_api/rknnrt version: fake"
echo "Warmup ..."
echo "   0: Elapse Time = 1.00ms, FPS = 1000.00"
echo "Begin perf ..."
i=0
while [ $i -lt {n} ]; do echo "   $i: Elapse Time = 0.50ms, FPS = 2000.00"; i=$((i+1)); done
echo ""
echo "Avg Time 0.50ms, Avg FPS = 2000.000"
exit {rc}
"""


class TestVendorExecution(unittest.TestCase):
    """Drives run_vendor_execution against a fake binary that prints the
    vendor output format: the real spawn/timestamp/parse path, no board."""
    def fake(self, d, n, rc=0):
        p = Path(d) / 'fake_rknn_benchmark'
        p.write_text(FAKE.replace('{n}', str(n)).replace('{rc}', str(rc)))
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
        return p

    def test_concurrent_processes_produce_measured_rows(self):
        with tempfile.TemporaryDirectory() as d:
            recs, rows = run_vendor_execution(self.fake(d, 5), os.devnull, ['0', '1'], 5,
                                              Path(d) / 'w', '', 30)
            self.assertEqual([r['proc_id'] for r in recs], ['proc0_core0', 'proc1_core1'])
            self.assertEqual([r['vendor_core_mask_arg'] for r in recs], [1, 2])
            self.assertEqual(len(rows), 10)
            for r in recs:
                self.assertEqual(r['returncode'], 0)
                self.assertEqual(r['vendor_self_reported']['avg_fps'], 2000.0)
                self.assertTrue(all(x['t_complete_ns'] >= r['t_begin_ns']
                                    for x in rows if x['proc_id'] == r['proc_id']))
            self.assertTrue((Path(d) / 'w' / 'proc0' / 'stdout.log').exists())

    def test_short_output_aborts_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as cm:
                run_vendor_execution(self.fake(d, 3), os.devnull, ['0'], 5, Path(d) / 'w', '', 30)
            self.assertIn('measured=3/5', str(cm.exception))

    def test_nonzero_exit_aborts_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as cm:
                run_vendor_execution(self.fake(d, 5, rc=3), os.devnull, ['0'], 5,
                                     Path(d) / 'w', '', 30)
            self.assertIn('rc=3', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
