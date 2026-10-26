"""multicontext_experiment end to end in both execution modes (#25), against
a fake rknnlite package on PYTHONPATH: the real RknnBackend, worker loop,
stdin barrier, per-process shards and merge run; only the NPU runtime is
replaced. The artifacts (run.json, requests.jsonl, analysis.json) must have
the same shape in both modes and a mode-agnostic reanalysis."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from multicontext_modes_analyze import evaluate, invocation  # noqa: E402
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


class EngineModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        (d / 'fake' / 'rknnlite').mkdir(parents=True)
        (d / 'fake' / 'rknnlite' / '__init__.py').write_text('')
        (d / 'fake' / 'rknnlite' / 'api.py').write_text(FAKE_RKNNLITE)
        (d / 'model.rknn').write_bytes(b'not a model')
        np.save(d / 'x.npy', np.zeros((1, 3, 4, 4), np.float32))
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
               '--cpus', ','.join(map(str, sorted(os.sched_getaffinity(0))))]
        if mode == 'processes':
            cmd.append('--processes')
        p = subprocess.run(cmd, capture_output=True, text=True, env=cls.env, timeout=300)
        if p.returncode != 0:
            raise AssertionError(f'{mode}: {p.stdout[-2000:]}\n{p.stderr[-2000:]}')
        rows = [json.loads(line) for line in (out / 'requests.jsonl').read_text().splitlines()]
        return out, json.loads((out / 'run.json').read_text()), rows

    def test_same_artifacts_and_rows_in_both_modes(self):
        for mode, (out, run, rows) in self.runs.items():
            self.assertEqual(run['configuration']['execution_mode'], mode)
            self.assertTrue((out / 'analysis.json').exists())
            # every context of every arm delivered exactly its requests, ids as in thread mode
            per_arm = {}
            for r in rows:
                per_arm.setdefault(r['arm'], {}).setdefault(r['context_id'], []).append(r['seq'])
            for arm, masks in run['configuration']['arm_masks'].items():
                self.assertEqual(sorted(per_arm[arm]), sorted(f'ctx{i}_core{m}' for i, m in enumerate(masks)), mode)
                for seqs in per_arm[arm].values():
                    self.assertEqual(sorted(seqs), list(range(REQUESTS)), mode)
            self.assertTrue(all(r['correct'] for r in rows), mode)
            self.assertEqual(set(self.runs['threads'][2][0]), set(rows[0]), 'row schema differs between modes')

    def test_processes_mode_records_each_worker(self):
        _, run, _ = self.runs['processes']
        procs = [p for e in run['executions'] for p in e['processes']]
        self.assertEqual(len(procs), sum(len(m) for m in run['configuration']['arm_masks'].values()))
        self.assertEqual(len({p['pid'] for p in procs}), len(procs))                # one interpreter each
        self.assertTrue(all(p['clock'] == 'clock_gettime(CLOCK_MONOTONIC)' for p in procs))
        self.assertTrue(all(p['cpus_allowed'] == run['cpus_allowed'] for p in procs))
        self.assertEqual(run['coverage']['gil_serialization'], 'not applicable: one interpreter per context')
        self.assertIsNone(self.runs['threads'][1]['executions'])

    def test_processes_mode_barrier_aligns_starts(self):
        _, _, rows = self.runs['processes']
        arm3 = [r for r in rows if r['arm'] == 'arm3_core0_core1']
        first = {}
        for r in arm3:
            first[r['context_id']] = min(first.get(r['context_id'], r['t_submit_ns']), r['t_submit_ns'])
        # both workers were warm and released together: first submits within 50 ms
        self.assertLess(max(first.values()) - min(first.values()), 50_000_000)

    def test_reanalysis_is_mode_agnostic(self):
        for mode, (out, _, _) in self.runs.items():
            before = (out / 'analysis.json').read_text()
            subprocess.run([sys.executable, str(ROOT / 'scripts' / 'multicontext_experiment.py'), '--reanalyze',
                            '--out', str(out)], check=True, capture_output=True, env=self.env)
            self.assertEqual((out / 'analysis.json').read_text(), before, mode)

    def test_analysis_reads_both_modes(self):
        for mode, (out, run, _) in self.runs.items():
            inv = invocation(out)
            self.assertEqual(inv['mode'], mode)
            self.assertGreater(inv['separate_vs_control'], 0)
            self.assertEqual(len(inv['per_repeat_throughput_rps']['arm3_core0_core1']), 1)
            self.assertFalse(inv['integrity']['valid'])     # 6 requests x 1 repeat is not the registered protocol
            self.assertTrue(inv['integrity']['all_correct'])


class Predictions(unittest.TestCase):
    def inv(self, ratio, sep=(68.0, 68.2, 67.9), ctl=(48.0, 48.1, 47.9), valid=True):
        return {'separate_vs_control': ratio, 'integrity': {'valid': valid},
                'per_repeat_throughput_rps': {'arm3_core0_core1': list(sep), 'arm5_core0_core0_control': list(ctl)}}

    def test_registered_outcome_passes(self):
        by = {(p, 'processes'): self.inv(1.42) for p in (1, 2)}
        by.update({(p, 'threads'): self.inv(1.15) for p in (1, 2)})
        self.assertEqual({v['result'] for v in evaluate(by).values()}, {'PASS'})

    def test_each_rule_can_fail(self):
        base = {(p, 'threads'): self.inv(1.15) for p in (1, 2)}
        res = evaluate({**base, (1, 'processes'): self.inv(1.20), (2, 'processes'): self.inv(1.42)})
        self.assertEqual(res['P1_processes_near_18']['result'], 'FAIL')          # outside the band
        self.assertEqual(res['P2_processes_above_threads']['result'], 'FAIL')    # gain 0.05
        res = evaluate({**base, (1, 'processes'): self.inv(1.42, ctl=(48.0, 70.0, 47.9)),
                        (2, 'processes'): self.inv(1.42)})
        self.assertEqual(res['P4_processes_repeats_separate']['result'], 'FAIL')
        res = evaluate({(1, 'processes'): self.inv(1.42), (1, 'threads'): self.inv(1.30)})
        self.assertEqual(res['P3_threads_reproduce_17']['result'], 'FAIL')
        res = evaluate({(1, 'processes'): self.inv(1.42)})                        # thread invocation missing
        self.assertIn('evidence missing', res['P2_processes_above_threads']['per_pass']['1']['detail'])


if __name__ == '__main__':
    unittest.main()
