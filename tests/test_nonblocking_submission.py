"""Non-blocking submission (#48, docs/design-engine-interface.md): the request
states and boundaries of run_one(), ORT run_async contexts, the conformance
rules for non-blocking rows, and #15's promotion item 3 over blocking and
non-blocking runs of both backends."""
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import benchmark  # noqa: E402
import engine  # noqa: E402
import multicontext_experiment as mc  # noqa: E402
from test_engine_conformance import X, fake_rknn, onnx_model  # noqa: E402

ENGINE = str(ROOT / 'scripts' / 'multicontext_experiment.py')


class FakeAsync:
    """A backend whose submit() completes on another thread, or never, or with an error."""
    def __init__(self, mode='ok'):
        self.mode = mode

    def submit(self, x):
        req = benchmark.AsyncRequest()
        if self.mode == 'ok':
            threading.Timer(0.001, req._complete, ([x], None, '')).start()
        elif self.mode == 'error':
            req._complete(None, None, 'boom')
        return req


class RunOne(unittest.TestCase):
    def test_blocking_boundaries(self):
        b = type('B', (), {'infer': lambda self, x: x})()
        out, t = mc.run_one(b, X, nonblocking=False)
        self.assertIs(out, X)
        self.assertEqual(set(t), {'t_submit_ns', 't_complete_ns'})
        self.assertLessEqual(t['t_submit_ns'], t['t_complete_ns'])

    def test_nonblocking_boundaries_and_order(self):
        out, t = mc.run_one(FakeAsync(), X, nonblocking=True)
        self.assertIs(out, X)
        self.assertEqual(set(t), {'t_submit_ns', 't_submit_return_ns', 't_complete_ns', 't_collected_ns'})
        self.assertLessEqual(t['t_submit_ns'], t['t_submit_return_ns'])
        self.assertLessEqual(t['t_submit_ns'], t['t_complete_ns'])
        self.assertLessEqual(t['t_complete_ns'], t['t_collected_ns'])

    def test_runtime_error_fails_the_request(self):
        with self.assertRaisesRegex(RuntimeError, 'failed in the runtime: boom'):
            mc.run_one(FakeAsync('error'), X, nonblocking=True)

    def test_a_request_that_never_completes_fails(self):
        with mock.patch.object(mc, 'COMPLETION_TIMEOUT_S', 0.05), \
                self.assertRaisesRegex(RuntimeError, 'never completed'):
            mc.run_one(FakeAsync('never'), X, nonblocking=True)


class OrtNonBlocking(unittest.TestCase):
    def test_submit_completes_off_thread_with_the_same_output(self):
        with tempfile.TemporaryDirectory() as d:
            m = onnx_model(Path(d) / 'id.onnx', 1)
            b = benchmark.OrtBackend(m, nonblocking=True)
            req = b.submit(X)
            self.assertTrue(req.done.wait(10))
            self.assertIsNone(req.error)
            self.assertIsInstance(req.t_complete_ns, int)
            np.testing.assert_array_equal(engine.single_output(req.outputs), b.infer(X))

    def test_capabilities_record_the_cost(self):
        with tempfile.TemporaryDirectory() as d:
            m = onnx_model(Path(d) / 'id.onnx', 1)
            nb = {c['name']: c for c in benchmark.OrtBackend(m, nonblocking=True).capabilities()}
            bl = {c['name']: c for c in benchmark.OrtBackend(m).capabilities()}
        self.assertEqual((nb['intra_op_threads']['accepted'], nb['submission']['accepted']), (2, 'run_async'))
        self.assertIn('RunAsync', nb['intra_op_threads']['note'])
        self.assertEqual((bl['intra_op_threads']['accepted'], bl['submission']['accepted']), (1, 'session.run'))

    def test_blocking_context_refuses_submit(self):
        with tempfile.TemporaryDirectory() as d:
            b = benchmark.OrtBackend(onnx_model(Path(d) / 'id.onnx', 1))
        with self.assertRaisesRegex(RuntimeError, 'nonblocking=True'):
            b.submit(X)


def row(**over):
    r = {'arm': 'a', 'repeat': 0, 'context_id': 'c', 'seq': 0, 't_submit_ns': 100, 't_submit_return_ns': 110,
         't_complete_ns': 150, 't_collected_ns': 160, 'latency_us': 0.05, 'correct': True, 'finite': True,
         'shape_ok': True, 'max_abs_error': 0.0}
    r.update(over)
    return r


NB_RUN = {'clocks': {'engine': engine.engine_clock(engine.NONBLOCKING_FIELDS)},
          'configuration': {'submission': 'nonblocking'}}


class NonBlockingRows(unittest.TestCase):
    def test_conforming_row(self):
        self.assertEqual(engine.check_rows([row()], NB_RUN), [])

    def test_completion_may_precede_the_handoff_return(self):
        # the callback can run before run_async returns: not a violation
        self.assertEqual(engine.check_rows([row(t_submit_return_ns=170)], NB_RUN), [])

    def test_boundary_violations(self):
        for over, expect in (({'t_submit_return_ns': 99}, 't_submit_return_ns < t_submit_ns'),
                             ({'t_collected_ns': 149}, 't_collected_ns < t_complete_ns'),
                             ({'t_collected_ns': 160.0}, 'integer ns')):
            found = engine.check_rows([row(**over)], NB_RUN)
            self.assertTrue(any(expect in m for m in found), (over, found))

    def test_missing_boundary(self):
        r = row()
        del r['t_collected_ns']
        self.assertTrue(any('missing' in m for m in engine.check_rows([r], NB_RUN)))

    def test_undeclared_without_the_extra_clock_fields(self):
        run = {'clocks': {'engine': engine.engine_clock()}, 'configuration': {'submission': 'nonblocking'}}
        self.assertTrue(any('not declared' in m for m in engine.check_rows([row()], run)))


def fix_git(out):
    run = json.loads((out / 'run.json').read_text())
    run.update(git_commit='0' * 40, git_dirty=False)          # isolate from the test checkout's state
    (out / 'run.json').write_text(json.dumps(run))
    return out


class Artifacts(unittest.TestCase):
    """Real engine runs: ORT non-blocking and blocking (both execution modes),
    and RKNN blocking on the fake runtime."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        onnx_model(d / 'id.onnx', 1)
        np.save(d / 'x.npy', X)
        np.save(d / 'ref.npy', X)
        base = [sys.executable, ENGINE, '--backend', 'ort', '--model', str(d / 'id.onnx'), '--input',
                str(d / 'x.npy'), '--reference', str(d / 'ref.npy'), '--atol', '0', '--rtol', '0',
                '--requests', '6', '--warmup', '2', '--repeats', '1']
        cls.runs = {}
        for name, extra in (('nb_threads', ['--nonblocking', '--backend-timestamps']),
                            ('nb_processes', ['--nonblocking', '--processes']),
                            ('ort_blocking', [])):
            out = d / name
            subprocess.run(base + extra + ['--out', str(out)], check=True, capture_output=True, timeout=300)
            cls.runs[name] = fix_git(out)
        env = fake_rknn(d)
        cls.rknn = d / 'rknn'
        subprocess.run([sys.executable, ENGINE, '--model', str(d / 'm.rknn'), '--input', str(d / 'xr.npy'),
                        '--reference', str(d / 'refr.npy'), '--requests', '4', '--warmup', '1', '--repeats', '1',
                        '--out', str(cls.rknn)], check=True, capture_output=True, env=env, timeout=300)
        fix_git(cls.rknn)
        cls.env = env
        cls.d = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_nonblocking_runs_conform_with_reanalysis(self):
        for name in ('nb_threads', 'nb_processes'):
            self.assertEqual(engine.check_run_dir(self.runs[name], mc.analyze), [], name)

    def test_nonblocking_declarations(self):
        run = json.loads((self.runs['nb_threads'] / 'run.json').read_text())
        self.assertEqual(run['schema_version'], 'multicontext-0.5')
        self.assertEqual(run['clocks']['engine']['fields'],
                         ['t_submit_ns', 't_complete_ns', 't_submit_return_ns', 't_collected_ns'])
        self.assertEqual((run['configuration']['submission'], run['configuration']['inflight_per_context']),
                         ('nonblocking', 1))
        self.assertIn('NOT comparable with blocking', run['coverage']['request_latency'])
        caps = {c['name']: c['status'] for c in run['capabilities']['run']}
        self.assertEqual(caps['submission'], 'accepted')

    def test_profiler_times_still_align_under_run_async(self):
        rows = [json.loads(line) for line in (self.runs['nb_threads'] / 'requests.jsonl').read_text().splitlines()]
        self.assertTrue(all('backend_t_start_us' in r and r['backend_dur_us'] > 0 for r in rows))

    def test_blocking_ort_run_is_unchanged_in_kind(self):
        run = json.loads((self.runs['ort_blocking'] / 'run.json').read_text())
        rows = [json.loads(line) for line in (self.runs['ort_blocking'] / 'requests.jsonl').read_text().splitlines()]
        self.assertEqual(run['configuration']['submission'], 'blocking')
        self.assertEqual(run['clocks']['engine']['fields'], ['t_submit_ns', 't_complete_ns'])
        self.assertFalse(any(k in r for r in rows for k in engine.NONBLOCKING_FIELDS))

    def test_promotion_passes_with_both_backends_and_both_submissions(self):
        report = engine.promotion([self.rknn, self.runs['nb_threads'], self.runs['ort_blocking']], mc.analyze)
        self.assertEqual({k: v['pass'] for k, v in report['items'].items()},
                         {'1_timestamps_unambiguous_both_backends': True,
                          '2_cross_domain_prevented_by_metadata': True,
                          '3_event_boundaries_blocking_and_nonblocking': True,
                          '4_conformance_both_backends': True})
        self.assertTrue(report['promote'])

    def test_promotion_item3_fails_without_a_nonblocking_run(self):
        report = engine.promotion([self.rknn, self.runs['ort_blocking']], mc.analyze)
        item3 = report['items']['3_event_boundaries_blocking_and_nonblocking']
        self.assertFalse(item3['pass'])
        self.assertFalse(item3['detail']['nonblocking_present'])

    def test_a_nonconforming_nonblocking_run_does_not_count(self):
        with tempfile.TemporaryDirectory() as t:
            bad = Path(t) / 'nb'
            shutil.copytree(self.runs['nb_threads'], bad)
            rows = [json.loads(line) for line in (bad / 'requests.jsonl').read_text().splitlines()]
            rows[0]['t_collected_ns'] = rows[0]['t_complete_ns'] - 1
            (bad / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            report = engine.promotion([self.rknn, bad, self.runs['ort_blocking']], mc.analyze)
        item3 = report['items']['3_event_boundaries_blocking_and_nonblocking']
        self.assertTrue(item3['detail']['nonblocking_present'])
        self.assertFalse(item3['detail']['conforming']['nonblocking'])
        self.assertFalse(item3['pass'])

    def test_rknn_nonblocking_refused_everywhere(self):
        d = self.d
        r = subprocess.run([sys.executable, ENGINE, '--nonblocking', '--model', str(d / 'm.rknn'), '--input',
                            str(d / 'xr.npy'), '--reference', str(d / 'refr.npy'), '--out', str(d / 'r_nb')],
                           capture_output=True, text=True, env=self.env)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('async_mode is a no-op, rknn_run always blocks (#21)', r.stderr)
        self.assertFalse((d / 'r_nb').exists())
        pp = str(ROOT / 'scripts' / 'process_parallel_experiment.py')
        w = subprocess.run([sys.executable, pp, '--worker', '--backend', 'rknn', '--nonblocking', '--model',
                            str(d / 'm.rknn'), '--shard-dir', str(d)], capture_output=True, text=True, env=self.env)
        self.assertEqual(w.returncode, 2)
        self.assertIn('async_mode is a no-op, rknn_run always blocks (#21)', w.stderr)
        top = subprocess.run([sys.executable, pp, '--engine', 'python', '--nonblocking', '--model',
                              str(d / 'm.rknn'), '--out', str(d / 'pp')], capture_output=True, text=True, env=self.env)
        self.assertEqual(top.returncode, 2)
        self.assertIn('worker-internal', top.stderr)


if __name__ == '__main__':
    unittest.main()
