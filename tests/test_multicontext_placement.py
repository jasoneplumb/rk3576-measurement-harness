"""Per-request placement in the multicontext engine (#44): worker() reads the
probe outside each t_submit..t_complete interval, both execution modes carry
the same placement fields end to end (fake rknnlite on PYTHONPATH, as
test_multicontext_modes), and the #44 analyzer classifies arm-3 repeats by the
registered rules."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from multicontext_experiment import worker  # noqa: E402
from multicontext_placement_analyze import (  # noqa: E402
    A53_MIN_FRACTION, PLACEMENT_FIELDS, SLOW_RPS, evaluate, invocation, repeat_record, request_on_a53)

FAKE_RKNNLITE = '''
import time
import numpy as np


class RKNNLite:
    NPU_CORE_AUTO, NPU_CORE_0, NPU_CORE_1, NPU_CORE_0_1 = 0, 1, 2, 3

    def load_rknn(self, path):
        return 0

    def init_runtime(self, core_mask=None):
        return 0

    def inference(self, inputs, data_format=None):
        time.sleep(0.002)
        return [np.zeros((1, 4), np.float32)]

    def release(self):
        pass
'''
REQUESTS, WARMUP = 6, 2
X = np.zeros((1, 3, 4, 4), np.float32)
REF = np.zeros(4, np.float32)
READING = {'cpu': 5, 'cpu_khz': 2208000, 'ddr_hz': 2736000000, 'npu_hz': 950000000}


class Log:
    """Shared event log: proves the placement reads bracket every call."""
    def __init__(self):
        self.events = []


class FakeBackend:
    def __init__(self, log):
        self.log = log

    def infer(self, x):
        self.log.events.append('infer')
        return np.zeros((1, 4), np.float32)


class FakePlacement:
    def __init__(self, log, reading=READING):
        self.log, self.reading = log, reading

    def __call__(self):
        self.log.events.append('placement')
        return dict(self.reading)


class TestWorkerPlacement(unittest.TestCase):
    def run_worker(self, with_placement):
        log, out = Log(), {}
        worker('ctx0_core0', FakeBackend(log), X, REF, 3, 1e-5, 1e-5, threading.Barrier(1), out,
               FakePlacement(log) if with_placement else None)
        self.assertIsNone(out['ctx0_core0']['error'])
        return log, out['ctx0_core0']['rows']

    def test_reads_bracket_each_call_never_inside(self):
        log, rows = self.run_worker(True)
        # the backend's call sits between the two placement reads, per request
        self.assertEqual(log.events, ['placement', 'infer', 'placement'] * 3)
        for r in rows:
            self.assertEqual({f: r[f] for f in PLACEMENT_FIELDS},
                             {f'{k}_before': v for k, v in READING.items()}
                             | {f'{k}_after': v for k, v in READING.items()})

    def test_default_rows_unchanged(self):
        log, rows = self.run_worker(False)
        self.assertEqual(log.events, ['infer'] * 3)
        self.assertFalse(any(f in r for r in rows for f in PLACEMENT_FIELDS))


class EnginePlacementModes(unittest.TestCase):
    """Both execution modes end to end, unpinned, with --record-placement."""
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        (d / 'fake' / 'rknnlite').mkdir(parents=True)
        (d / 'fake' / 'rknnlite' / '__init__.py').write_text('')
        (d / 'fake' / 'rknnlite' / 'api.py').write_text(FAKE_RKNNLITE)
        (d / 'model.rknn').write_bytes(b'not a model')
        np.save(d / 'x.npy', X)
        np.save(d / 'ref.npy', np.zeros((1, 4), np.float32))
        cls.env = {**os.environ, 'PYTHONPATH': str(d / 'fake')}
        cls.runs = {mode: cls.run_engine(d, mode) for mode in ('threads', 'processes')}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_engine(cls, d, mode):
        out = d / f'out_{mode}'
        cmd = [sys.executable, str(ROOT / 'scripts' / 'multicontext_experiment.py'),
               '--model', str(d / 'model.rknn'), '--input', str(d / 'x.npy'), '--reference', str(d / 'ref.npy'),
               '--requests', str(REQUESTS), '--warmup', str(WARMUP), '--repeats', '1', '--out', str(out),
               '--record-placement']
        if mode == 'processes':
            cmd.append('--processes')
        p = subprocess.run(cmd, capture_output=True, text=True, env=cls.env, timeout=300)
        if p.returncode != 0:
            raise AssertionError(f'{mode}: {p.stdout[-2000:]}\n{p.stderr[-2000:]}')
        rows = [json.loads(line) for line in (out / 'requests.jsonl').read_text().splitlines()]
        return out, json.loads((out / 'run.json').read_text()), rows

    def test_rows_carry_placement_fields_in_both_modes(self):
        for mode, (_, run, rows) in self.runs.items():
            self.assertTrue(run['configuration']['record_placement'], mode)
            for r in rows:
                self.assertTrue(all(f in r for f in PLACEMENT_FIELDS), (mode, sorted(r)))
            if sys.platform == 'linux':     # procfs present: a real CPU id per read
                self.assertTrue(all(isinstance(r[f], int) for r in rows for f in ('cpu_before', 'cpu_after')),
                                mode)
        self.assertEqual(set(self.runs['threads'][2][0]), set(self.runs['processes'][2][0]),
                         'row schema differs between modes')

    def test_run_json_declares_placement(self):
        for mode, (_, run, _) in self.runs.items():
            self.assertEqual(run['schema_version'], 'multicontext-0.4', mode)
            self.assertIsNone(run['cpus_requested'], mode)   # unpinned, the #44 condition
            self.assertTrue(run['coverage']['cpu_placement'].startswith('per request'), mode)
            self.assertTrue(run['coverage']['cpu_ddr_npu_frequency'].startswith('per request'), mode)
            self.assertTrue(any('probe cost' in n for n in run['notes']), mode)

    def test_reanalysis_unchanged_by_placement_fields(self):
        for mode, (out, _, _) in self.runs.items():
            before = (out / 'analysis.json').read_text()
            subprocess.run([sys.executable, str(ROOT / 'scripts' / 'multicontext_experiment.py'), '--reanalyze',
                            '--out', str(out)], check=True, capture_output=True, env=self.env)
            self.assertEqual((out / 'analysis.json').read_text(), before, mode)

    def test_orchestrator_rejects_worker_internal_flag(self):
        # process_parallel_experiment's own run.json never declares placement in
        # config/coverage, so its orchestrator path must refuse the flag (G5)
        p = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'process_parallel_experiment.py'),
                            '--engine', 'python', '--record-placement'],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn('worker-internal', p.stderr)

    def test_analyzer_reads_both_modes(self):
        for mode, (out, run, _) in self.runs.items():
            inv = invocation(out)
            self.assertEqual(inv['mode'], mode)
            self.assertEqual(len(inv['arm3']), 1)
            rec = inv['arm3'][0]
            self.assertGreater(rec['throughput_rps'], 0)
            self.assertEqual(sorted(rec['a53_fraction']), ['ctx0_core0', 'ctx1_core1'])
            self.assertTrue(inv['integrity']['record_placement'])
            self.assertTrue(inv['integrity']['unpinned'])
            self.assertFalse(inv['integrity']['artifacts_registered'])  # fake model, not the pinned ResNet50
            self.assertFalse(inv['integrity']['valid'])     # 6 requests x 1 repeat is not the registered protocol


def row(ctx, correct=True, cpu_before=5, cpu_after=5, t0=0, t1=10**9):
    return {'context_id': ctx, 'correct': correct, 't_submit_ns': t0, 't_complete_ns': t1,
            'cpu_before': cpu_before, 'cpu_after': cpu_after}


class TestRegisteredClassification(unittest.TestCase):
    def test_request_on_a53(self):
        self.assertTrue(request_on_a53(row('c', cpu_before=2, cpu_after=5)))
        self.assertTrue(request_on_a53(row('c', cpu_before=6, cpu_after=0)))
        self.assertFalse(request_on_a53(row('c', cpu_before=4, cpu_after=7)))
        self.assertFalse(request_on_a53(row('c', cpu_before=None, cpu_after=None)))

    def test_repeat_record_slow_and_attribution(self):
        # ctx0: 1 of 4 requests seen on A53 (0.25, at the threshold); ctx1 clean.
        # 7 validated requests over a 0.1 s window -> 70 rps, fast.
        rows = ([row('ctx0', cpu_before=1)] + [row('ctx0')] * 3 + [row('ctx1')] * 4)
        rows[-1] = row('ctx1', correct=False)
        for r in rows:
            r['t_complete_ns'] = 10**8
        rec = repeat_record(rows)
        self.assertEqual((rec['validated'], rec['requests']), (7, 8))
        self.assertAlmostEqual(rec['throughput_rps'], 70.0)
        self.assertFalse(rec['slow'])
        self.assertEqual(rec['a53_fraction'], {'ctx0': 0.25, 'ctx1': 0.0})
        self.assertTrue(rec['a53_attributed'])              # >= 0.25 attributes
        # below both thresholds: slow iff < 60 rps, clean iff all fractions < 0.25
        slow = repeat_record([row('ctx0', t1=2 * 10**8), row('ctx1', t1=2 * 10**8)])
        self.assertTrue(slow['slow'])
        self.assertFalse(slow['a53_attributed'])


def rec(rps, frac=0.0):
    return {'throughput_rps': rps, 'slow': rps < SLOW_RPS,
            'a53_fraction': {'ctx0_core0': frac, 'ctx1_core1': 0.0},
            'a53_attributed': frac >= A53_MIN_FRACTION}


def inv(recs, valid=True):
    return {'arm3': dict(enumerate(recs)), 'integrity': {'valid': valid}}


THREADS_BIMODAL = (rec(55.0, 0.9), rec(64.0), rec(54.8, 0.6))   # 2 slow, both A53-attributed
PROCESSES_MOSTLY_CLEAN = (rec(66.0), rec(67.0), rec(55.2, 0.8))


class TestPredictions(unittest.TestCase):
    def by(self, threads=THREADS_BIMODAL, processes=PROCESSES_MOSTLY_CLEAN):
        out = {}
        for p in (1, 2):
            out[(p, 'threads')], out[(p, 'processes')] = inv(threads), inv(processes)
        return out

    def test_registered_outcome_passes(self):
        res = evaluate(self.by())   # P2: clean medians 66.5 / 64.0 = 1.039, in band
        self.assertEqual({k: v['result'] for k, v in res.items()},
                         {k: 'PASS' for k in res})

    def test_p1_fails_on_a_slow_but_clean_repeat(self):
        res = evaluate(self.by(threads=THREADS_BIMODAL + (rec(55.0, 0.0),)))
        self.assertEqual(res['P1_placement_predicts_speed']['result'], 'FAIL')

    def test_p2_band_and_missing_clean_evidence(self):
        res = evaluate(self.by(processes=(rec(70.0), rec(70.5), rec(69.5))))    # ratio 70/64 = 1.094
        self.assertEqual(res['P2_residual_interpreter_effect']['result'], 'FAIL')
        res = evaluate(self.by(threads=(rec(55.0, 0.9), rec(54.0, 0.8), rec(55.5, 0.7))))
        self.assertEqual(res['P2_residual_interpreter_effect']['result'], 'FAIL')
        self.assertIn('evidence missing', res['P2_residual_interpreter_effect']['per_pass']['1']['detail'])

    def test_p3_needs_strictly_more_thread_attributions(self):
        self.assertEqual(evaluate(self.by())['P3_threads_more_a53']['result'], 'PASS')    # 4 > 2 pooled
        res = evaluate(self.by(processes=THREADS_BIMODAL))
        self.assertEqual(res['P3_threads_more_a53']['result'], 'FAIL')                    # equal counts
        res = evaluate(self.by(threads=(rec(66.0),), processes=(rec(67.0),)))
        self.assertEqual(res['P3_threads_more_a53']['result'], 'FAIL')                    # zero anywhere

    def test_integrity_and_missing_invocation_fail(self):
        res = evaluate({**self.by(), (2, 'threads'): inv(THREADS_BIMODAL, valid=False)})
        self.assertEqual(res['V_integrity']['result'], 'FAIL')
        res = evaluate({(1, 'threads'): inv(THREADS_BIMODAL)})     # processes invocation missing
        self.assertEqual(res['P2_residual_interpreter_effect']['result'], 'FAIL')
        self.assertIn('evidence missing', res['P1_placement_predicts_speed']['per_pass']['1']['detail'])


if __name__ == '__main__':
    unittest.main()
