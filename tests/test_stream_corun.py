"""Issue #20 STREAM co-run: STREAM output parsing, the overlap arithmetic,
the registered validity and prediction rules, and the background loop's
process mechanics against a fake STREAM binary."""
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

from stream_corun import (STREAM_ARRAY_SIZE, StreamLoop, coverage, evaluate, parse_stream, separated,
                          stream_invocation, stream_valid, threads_bound)

STREAM_OUT = """-------------------------------------------------------------
STREAM version $Revision: 5.10 $
-------------------------------------------------------------
This system uses 8 bytes per array element.
-------------------------------------------------------------
Array size = 20000000 (elements), Offset = 0 (elements)
Memory per array = 152.6 MiB (= 0.1 GiB).
Total memory required = 457.8 MiB (= 0.4 GiB).
Each kernel will be executed 100 times.
 The *best* time for each kernel (excluding the first iteration)
 will be used to compute the reported bandwidth.
-------------------------------------------------------------
Number of Threads requested = 4
Number of Threads counted = 4
-------------------------------------------------------------
Function    Best Rate MB/s  Avg time     Min time     Max time
Copy:           10486.4     0.030835     0.030516     0.031406
Scale:          10305.9     0.031270     0.031050     0.031645
Add:            11084.9     0.043616     0.043298     0.044073
Triad:          11060.6     0.043704     0.043394     0.044190
-------------------------------------------------------------
Solution Validates: avg error less than 1.000000e-13 on all three arrays
-------------------------------------------------------------
"""


def bound(cpus):
    return {str(100 + i): {'cpus_allowed_list': str(c), 'cpu': c} for i, c in enumerate(cpus)}


class ParseStream(unittest.TestCase):
    def test_fields(self):
        r = parse_stream(STREAM_OUT)
        self.assertEqual((r['version'], r['array_size'], r['ntimes'], r['threads_counted'], r['validates']),
                         ('5.10', 20000000, 100, 4, True))
        self.assertEqual(r['kernels']['Triad']['best_rate_mbs'], 11060.6)
        self.assertEqual(r['kernels']['Copy']['max_time_s'], 0.031406)

    def test_avg_rate_from_avg_time(self):
        triad = parse_stream(STREAM_OUT)['kernels']['Triad']
        self.assertAlmostEqual(triad['avg_rate_mbs'], 24 * 20000000 / 0.043704 / 1e6)
        self.assertLess(triad['avg_rate_mbs'], triad['best_rate_mbs'])

    def test_failed_validation_and_truncated_output(self):
        r = parse_stream(STREAM_OUT.replace('Solution Validates', 'Failed Validation'))
        self.assertFalse(r['validates'])
        self.assertEqual(parse_stream('')['kernels'], {})


class Validity(unittest.TestCase):
    def inv(self, **kw):
        return {'returncode': 0, **parse_stream(STREAM_OUT), 'threads': bound([4, 5, 6, 7]), **kw}

    def test_registered_invocation(self):
        self.assertEqual(STREAM_ARRAY_SIZE, 20000000)
        self.assertTrue(stream_valid(self.inv()))

    def test_binding_rules(self):
        self.assertFalse(threads_bound(bound([4, 4, 6, 7])))        # two threads on one core
        self.assertFalse(threads_bound(bound([3, 5, 6, 7])))        # an A53 core
        self.assertFalse(threads_bound(bound([4, 5, 6])))           # a thread missing
        self.assertFalse(threads_bound({'1': {'cpus_allowed_list': '4-7', 'cpu': 4}, **bound([5, 6, 7])}))

    def test_invalid_invocations(self):
        self.assertFalse(stream_valid(self.inv(returncode=-15)))
        self.assertFalse(stream_valid(self.inv(threads_counted=3)))
        self.assertFalse(stream_valid(self.inv(array_size=1000)))
        self.assertFalse(stream_valid(self.inv(threads={})))


class Coverage(unittest.TestCase):
    def test_union_of_intervals(self):
        self.assertEqual(coverage(10, 20, [(0, 30)]), 1.0)
        self.assertEqual(coverage(10, 20, [(0, 12), (12, 30)]), 1.0)
        self.assertAlmostEqual(coverage(10, 20, [(0, 12), (14, 30)]), 0.8)
        self.assertAlmostEqual(coverage(10, 20, [(5, 15), (8, 18)]), 0.8)      # overlapping, counted once
        self.assertEqual(coverage(10, 20, []), 0.0)
        self.assertIsNone(coverage(20, 10, [(0, 30)]))


class Rules(unittest.TestCase):
    def test_separated(self):
        self.assertTrue(separated([10000, 10100, 10050], [9000, 9100, 9050], 'down', 0.98)[0])
        self.assertFalse(separated([10000, 10100, 10050], [9000, 10050, 9050], 'down', 0.98)[0])   # overlap
        self.assertFalse(separated([10000, 10100, 10050], [9900, 9950, 9990], 'down', 0.98)[0])    # too small
        self.assertTrue(separated([26.0, 26.1, 26.2], [27.0, 27.1, 27.2], 'up', 1.02)[0])
        self.assertFalse(separated([26.0, 26.1], [27.0, 27.1, 27.2], 'up', 1.02)[0])               # 2 values

    def synthetic(self, p, slow=0.9, slower=1.05):
        def arm(name, **kw):
            return {'arm': name, 'overlap': {'ok': True}, 'a72_max_share': 1.0, **kw}
        triad = lambda f: {'Triad': {'avg_rate_mbs': [10000 * f, 10010 * f, 10020 * f]}}
        dv = {'ddr_at_max': 1.0, 'npu_at_max': 1.0}
        return {(p, 'S'): arm('S', stream=triad(1)), (p, 'CS'): arm('CS', stream=triad(slow)),
                (p, 'N'): arm('N', bench={'run_medians_us': [33600, 33650, 33700], 'dvfs': dv}),
                (p, 'CN'): arm('CN', bench={'run_medians_us': [x * slower for x in (33600, 33650, 33700)],
                                            'dvfs': dv}),
                (p, 'V'): arm('V', vendor={'invocation_medians_ms': [23.0, 23.1, 23.05]}),
                (p, 'CV'): arm('CV', vendor={'invocation_medians_ms': [24.5, 24.6, 24.55]})}

    def test_evaluate(self):
        by = {**self.synthetic(1), **self.synthetic(2)}
        res = {k: v['result'] for k, v in evaluate(by).items()}
        self.assertEqual(set(res.values()), {'PASS'}, res)
        by = {**self.synthetic(1), **self.synthetic(2, slow=0.995)}             # pass 2: no STREAM effect
        self.assertEqual(evaluate(by)['P1_stream_slowed_by_npu']['result'], 'FAIL')

    def test_missing_arm_fails(self):
        by = self.synthetic(1)
        del by[(1, 'CV')]
        res = evaluate(by)
        self.assertEqual(res['P3_vendor_rknn_run_slowed_by_stream']['result'], 'FAIL')
        self.assertIn('evidence missing', res['P3_vendor_rknn_run_slowed_by_stream']['per_pass']['1']['detail'])


@unittest.skipUnless(hasattr(os, 'sched_getaffinity') and Path('/proc/self/task').exists(), 'needs Linux procfs')
class Processes(unittest.TestCase):
    """The loop and the single invocation against a fake STREAM: a shell
    script that sleeps, then prints the fixture."""

    def fake(self, d, seconds):
        p = Path(d) / 'stream'
        out = Path(d) / 'out.txt'
        out.write_text(STREAM_OUT)
        p.write_text(f'#!/bin/sh\nsleep {seconds}\ncat {out}\n')
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
        return str(p)

    def test_invocation_records_lifetime_and_output(self):
        cpus = sorted(os.sched_getaffinity(0))
        with tempfile.TemporaryDirectory() as d:
            inv = stream_invocation(self.fake(d, 0.3), Path(d) / 's.txt', cpus=cpus, probe_delay=0.05)
        self.assertEqual(inv['returncode'], 0)
        self.assertGreater(inv['t_end_ns'], inv['t_start_ns'])
        self.assertEqual(inv['kernels']['Triad']['best_rate_mbs'], 11060.6)
        self.assertTrue(inv['threads'])                                  # probed while it ran
        self.assertFalse(stream_valid(inv))                              # one thread, not four bound ones

    def test_loop_runs_back_to_back_and_terminates_the_last(self):
        cpus = sorted(os.sched_getaffinity(0))
        with tempfile.TemporaryDirectory() as d:
            loop = StreamLoop(self.fake(d, 0.2), d, cpus=cpus, probe_delay=0.05)
            loop.start()
            time.sleep(0.9)
            loop.stop()
        inv = loop.invocations
        self.assertGreaterEqual(len(inv), 2)
        self.assertTrue(all(i['returncode'] == 0 and 'kernels' in i for i in inv[:-1]))
        self.assertTrue(inv[-1]['terminated'] or inv[-1]['returncode'] == 0)
        for a, b in zip(inv, inv[1:]):                                   # back to back: no overlap
            self.assertLessEqual(a['t_end_ns'], b['t_start_ns'])
        self.assertAlmostEqual(coverage(inv[0]['t_start_ns'], inv[-1]['t_end_ns'],
                                        [(i['t_start_ns'], i['t_end_ns']) for i in inv]), 1.0, delta=0.05)


if __name__ == '__main__':
    unittest.main()
