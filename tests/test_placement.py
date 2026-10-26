"""Per-call CPU placement and frequency (#24): read outside the timed region,
recorded as an extension of the sample schema (old results still verify),
and checked by the independent verifier against the verified affinity."""
import json
import os
import sys
import tempfile
import types
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

import benchmark
import recompute_summary

X = np.zeros((1, 3, 32, 32), np.float32)
REF = np.zeros((1, 4, 1, 1), np.float32)


def stat_line(processor, comm='python3'):
    """A /proc/<pid>/stat line: pid (comm) then fields 3..52, field 39 set."""
    fields = ['S'] + [str(n) for n in range(4, 53)]
    fields[39 - 3] = str(processor)
    return f'4242 ({comm}) ' + ' '.join(fields) + '\n'


class Log:
    """Shared event log: proves the placement reads bracket the timed call."""
    def __init__(self):
        self.events = []


class FakeBackend:
    def __init__(self, log):
        self.log = log

    def infer(self, x):
        self.log.events.append('infer')
        return np.zeros((1, 4, 1, 1), np.float32)

    def close(self):
        pass


class FakePlacement:
    def __init__(self, log, cpu=5, khz=2208000, ddr=2736000000, npu=950000000):
        self.log, self.reading = log, {'cpu': cpu, 'cpu_khz': khz, 'ddr_hz': ddr, 'npu_hz': npu}

    def __call__(self):
        self.log.events.append('placement')
        return dict(self.reading)


class TestStatProcessor(unittest.TestCase):
    def test_field_39(self):
        self.assertEqual(benchmark.stat_processor(stat_line(6)), 6)

    def test_comm_with_spaces_and_parenthesis(self):
        self.assertEqual(benchmark.stat_processor(stat_line(3, comm='a b) c')), 3)


class TestPlacement(unittest.TestCase):
    def sysfs(self, tmp):
        root = Path(tmp, 'cpufreq')
        for name, cpus, khz in (('policy0', '0 1 2 3', '408000'), ('policy4', '4 5 6 7', '2208000')):
            (root / name).mkdir(parents=True)
            (root / name / 'related_cpus').write_text(cpus + '\n')
            (root / name / 'scaling_cur_freq').write_text(khz + '\n')
        devfreq = Path(tmp, 'devfreq')
        for name, hz in (('dmc', '1320000000'), ('27700000.npu', '950000000'), ('27800000.gpu', '300000000')):
            (devfreq / name).mkdir(parents=True)
            (devfreq / name / 'cur_freq').write_text(hz + '\n')
        return root, devfreq

    def test_cpu_its_policy_frequency_and_devfreq(self):
        with tempfile.TemporaryDirectory() as tmp:
            stat = Path(tmp, 'stat')
            cpufreq, devfreq = self.sysfs(tmp)
            probe = benchmark.Placement(cpufreq, stat, devfreq)
            for cpu, khz in ((6, 2208000), (1, 408000)):
                stat.write_text(stat_line(cpu))
                self.assertEqual(probe(), {'cpu': cpu, 'cpu_khz': khz, 'ddr_hz': 1320000000,
                                           'npu_hz': 950000000})

    def test_cpu_without_policy_has_no_frequency(self):
        with tempfile.TemporaryDirectory() as tmp:
            stat = Path(tmp, 'stat')
            stat.write_text(stat_line(9))
            cpufreq, devfreq = self.sysfs(tmp)
            reading = benchmark.Placement(cpufreq, stat, devfreq)()
            self.assertEqual((reading['cpu'], reading['cpu_khz']), (9, None))

    def test_absent_procfs_and_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            reading = benchmark.Placement(Path(tmp, 'none'), Path(tmp, 'no_stat'), Path(tmp, 'none'))()
            self.assertEqual(reading, {'cpu': None, 'cpu_khz': None, 'ddr_hz': None, 'npu_hz': None})

    @unittest.skipUnless(Path('/proc/thread-self/stat').exists(), 'needs Linux procfs')
    def test_real_procfs_cpu_is_allowed(self):
        self.assertIn(benchmark.Placement()()['cpu'], benchmark.cpus_allowed())


class TestRunMeasurementPlacement(unittest.TestCase):
    def test_reads_bracket_each_timed_call_never_inside(self):
        log = Log()
        warmup, iterations = 2, 3
        rows, _ = benchmark.run_measurement(FakeBackend(log), 'rknn', X, REF, warmup, iterations, 1,
                                            atol=1e-5, rtol=1e-5, trace=uuid.uuid4().hex,
                                            placement=FakePlacement(log))
        # warm-up calls, then placement / timed call / placement per iteration,
        # then the untimed shape probe
        want = ['infer'] * warmup + ['placement', 'infer', 'placement'] * iterations + ['infer']
        self.assertEqual(log.events, want)
        self.assertEqual({tuple(r[f] for f in recompute_summary.PLACEMENT_FIELDS) for r in rows},
                         {(5, 2208000, 2736000000, 950000000) * 2})

    def test_default_rows_unchanged(self):
        rows, _ = benchmark.run_measurement(FakeBackend(Log()), 'ort', X, REF, 0, 2, 1,
                                            atol=1e-5, rtol=1e-5, trace=uuid.uuid4().hex)
        self.assertFalse(any(k.startswith('cpu_') for r in rows for k in r))


class TestPin(unittest.TestCase):
    def test_no_request_records_allowed(self):
        requested, allowed = benchmark.pin(types.SimpleNamespace(cpus=None))
        self.assertIsNone(requested)
        if Path('/proc/self/status').exists():
            self.assertEqual(allowed, sorted(os.sched_getaffinity(0)))

    @unittest.skipUnless(hasattr(os, 'sched_setaffinity'), 'needs Linux affinity')
    def test_request_is_applied_and_verified(self):
        before = sorted(os.sched_getaffinity(0))
        try:
            requested, allowed = benchmark.pin(types.SimpleNamespace(cpus=str(before[0])))
            self.assertEqual(requested, [before[0]])
            self.assertEqual(allowed, [before[0]])
        finally:
            os.sched_setaffinity(0, before)


def write_results(d, rows, summary):
    (d / 'rknn_samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (d / 'rknn_summary.json').write_text(json.dumps(summary))


def results(placement, iterations=4, repeats=3, **summary_extra):
    rows, reports = benchmark.run_measurement(FakeBackend(Log()), 'rknn', X, REF, 0, iterations, repeats,
                                              atol=1e-5, rtol=1e-5, trace=uuid.uuid4().hex,
                                              placement=placement)
    medians = [r['stages']['inference_us']['median_us'] for r in reports]
    summary = {'iterations': iterations, 'repeats': repeats, 'all_correct': True, 'run_reports': reports,
               'run_inference_median_us': medians, 'run_median_range_us': max(medians) - min(medians),
               **summary_extra}
    return rows, summary


class TestVerifierPlacement(unittest.TestCase):
    def verify(self, rows, summary):
        with tempfile.TemporaryDirectory() as tmp:
            write_results(Path(tmp), rows, summary)
            return recompute_summary.verify(tmp)

    def test_new_results_verify(self):
        rows, summary = results(FakePlacement(Log()), placement_recorded=True, cpus_allowed=[4, 5, 6, 7])
        ok, mismatches = self.verify(rows, summary)
        self.assertTrue(ok, mismatches)

    def test_old_results_without_placement_still_verify(self):
        rows, summary = results(None)                   # a schema 1.2 summary: no placement keys at all
        ok, mismatches = self.verify(rows, summary)
        self.assertTrue(ok, mismatches)

    def test_cpu_outside_verified_affinity(self):
        rows, summary = results(FakePlacement(Log()), placement_recorded=True, cpus_allowed=[4, 5, 6, 7])
        rows[2]['cpu_after'] = 1
        ok, mismatches = self.verify(rows, summary)
        self.assertFalse(ok)
        self.assertTrue(any('cpu_after: cpu 1 outside cpus_allowed [4, 5, 6, 7]' in m for m in mismatches),
                        mismatches)

    def test_missing_and_malformed_fields(self):
        rows, summary = results(FakePlacement(Log()), placement_recorded=True, cpus_allowed=[4, 5, 6, 7])
        del rows[0]['cpu_khz_before']
        rows[1]['cpu_before'] = 'big'
        ok, mismatches = self.verify(rows, summary)
        self.assertFalse(ok)
        self.assertTrue(any('placement_recorded but cpu_khz_before missing' in m for m in mismatches), mismatches)
        self.assertTrue(any("cpu_before: not a non-negative integer ('big')" in m for m in mismatches), mismatches)

    def test_null_fields_allowed_where_procfs_absent(self):
        rows, summary = results(FakePlacement(Log(), cpu=None, khz=None, ddr=None, npu=None),
                                placement_recorded=True, cpus_allowed=None)
        ok, mismatches = self.verify(rows, summary)
        self.assertTrue(ok, mismatches)


if __name__ == '__main__':
    unittest.main()
