"""Engine interface v0.1 conformance (#14, docs/design-engine-interface.md):
all-outputs behaviour on both backends, clock-namespace and request-state
semantics, and artifact validation of real engine output (and of tampered
copies, which must be caught)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))         # the shared fake runtime lives in a sibling test module

import benchmark  # noqa: E402
import engine  # noqa: E402
from multicontext_experiment import analyze  # noqa: E402
from test_multicontext_modes import FAKE_RKNNLITE, REQUESTS, WARMUP  # noqa: E402


def onnx_model(path, n_outputs):
    """A float (1, 4) -> n outputs graph: y0 = x, y1 = -x."""
    import onnx
    from onnx import TensorProto, helper
    ops = [helper.make_node('Identity', ['x'], ['y0']), helper.make_node('Neg', ['x'], ['y1'])][:n_outputs]
    graph = helper.make_graph(ops, 'g', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4])],
                              [helper.make_tensor_value_info(f'y{i}', TensorProto.FLOAT, [1, 4])
                               for i in range(n_outputs)])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8), str(path))
    return str(path)


class FakeRuntime:
    """Installs a fake rknnlite.api whose inference returns n outputs."""
    def __init__(self, n_outputs):
        self.n = n_outputs

    def __enter__(self):
        n = self.n

        class RKNNLite:
            NPU_CORE_AUTO, NPU_CORE_0, NPU_CORE_1, NPU_CORE_0_1 = 0, 1, 2, 3
            def load_rknn(self, path): return 0
            def init_runtime(self, core_mask=None): return 0
            def inference(self, inputs, data_format=None):
                return [np.full((1, 2 + i), i, np.float32) for i in range(n)]
            def release(self): pass
        api = types.ModuleType('rknnlite.api')
        api.RKNNLite = RKNNLite
        pkg = types.ModuleType('rknnlite')
        pkg.api = api
        self.saved = {k: sys.modules.get(k) for k in ('rknnlite', 'rknnlite.api')}
        sys.modules.update({'rknnlite': pkg, 'rknnlite.api': api})
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


X = np.arange(4, dtype=np.float32).reshape(1, 4)


class AllOutputsOrt(unittest.TestCase):
    def test_every_output_in_order_with_name_and_shape(self):
        with tempfile.TemporaryDirectory() as d:
            b = benchmark.OrtBackend(onnx_model(Path(d) / 'two.onnx', 2))
            outs = b.infer_all(X)
        self.assertEqual([(o.index, o.name, o.shape, o.dtype) for o in outs],
                         [(0, 'y0', (1, 4), 'float32'), (1, 'y1', (1, 4), 'float32')])
        np.testing.assert_array_equal(outs[0].data, X)
        np.testing.assert_array_equal(outs[1].data, -X)

    def test_infer_refuses_a_multi_output_model(self):
        with tempfile.TemporaryDirectory() as d:
            b = benchmark.OrtBackend(onnx_model(Path(d) / 'two.onnx', 2))
            with self.assertRaises(engine.MultipleOutputsError):
                b.infer(X)

    def test_single_output_infer_is_the_whole_output_set(self):
        with tempfile.TemporaryDirectory() as d:
            b = benchmark.OrtBackend(onnx_model(Path(d) / 'one.onnx', 1))
            y, outs = b.infer(X), b.infer_all(X)
        self.assertEqual(len(outs), 1)
        np.testing.assert_array_equal(y, outs[0].data)


class AllOutputsRknn(unittest.TestCase):
    def test_every_output_in_order_with_shape_names_unexposed(self):
        with tempfile.TemporaryDirectory() as d, FakeRuntime(3):
            (Path(d) / 'm.rknn').write_bytes(b'x')
            b = benchmark.RknnBackend(str(Path(d) / 'm.rknn'))
            outs = b.infer_all(np.zeros((1, 3, 4, 4), np.float32))
            with self.assertRaises(engine.MultipleOutputsError):
                b.infer(np.zeros((1, 3, 4, 4), np.float32))
        self.assertEqual([(o.index, o.name, o.shape) for o in outs],
                         [(0, None, (1, 2)), (1, None, (1, 3)), (2, None, (1, 4))])

    def test_single_output(self):
        with tempfile.TemporaryDirectory() as d, FakeRuntime(1):
            (Path(d) / 'm.rknn').write_bytes(b'x')
            b = benchmark.RknnBackend(str(Path(d) / 'm.rknn'))
            self.assertEqual(b.infer(np.zeros((1, 3, 4, 4), np.float32)).shape, (1, 2))


class Clocks(unittest.TestCase):
    def test_no_cross_domain_arithmetic(self):
        a, b = engine.Stamp('engine', 2000), engine.Stamp('engine', 500)
        self.assertEqual(a - b, 1500)
        with self.assertRaises(engine.CrossDomainError):
            a - engine.Stamp('ort_profiler', 500, 'us')
        with self.assertRaises(engine.CrossDomainError):
            a - engine.Stamp('engine', 500, 'us')              # same name, other unit: still refused

    def test_engine_clock_is_the_perf_counter(self):
        c = engine.engine_clock()
        self.assertEqual(c['implementation'], time.get_clock_info('perf_counter').implementation)
        self.assertEqual((c['namespace'], c['unit'], c['fields']), ('engine', 'ns', ['t_submit_ns', 't_complete_ns']))
        t0 = engine.engine_now()
        self.assertGreaterEqual(engine.engine_now() - t0, 0)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux clock')
    def test_linux_engine_clock_is_clock_monotonic(self):
        self.assertEqual(engine.engine_clock()['implementation'], 'clock_gettime(CLOCK_MONOTONIC)')


class StatesAndCapabilities(unittest.TestCase):
    def test_lifecycle(self):
        s = 'created'
        for nxt in ('prepared', 'submitted', 'completed', 'collected'):
            s = engine.advance(s, nxt)
        for illegal in (('created', 'completed'), ('submitted', 'cancelled'), ('collected', 'error'),
                        ('error', 'created')):
            with self.assertRaises(ValueError):
                engine.advance(*illegal)
        self.assertTrue(all(t not in engine.TRANSITIONS for t in engine.TERMINAL))

    def test_status_kept_apart(self):
        self.assertEqual(engine.capability('core_mask', '0')['status'], 'unknown')
        self.assertEqual(engine.capability('core_mask', '0', None)['status'], 'rejected')
        self.assertEqual(engine.capability('cpus', [4, 5], [4, 5])['status'], 'accepted')
        self.assertEqual(engine.capability('cpus', None)['status'], 'not_requested')
        self.assertIsNone(engine.capability('core_mask', '0')['accepted'])   # unknown is never a value


@unittest.skipUnless(hasattr(os, 'sched_getaffinity'), 'needs Linux')
class Artifacts(unittest.TestCase):
    """check_run_dir on real engine output, and on copies tampered one way each."""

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
        cls.out = d / 'run'
        # a clean git state is part of conformance; the test checkout may be dirty, so the
        # engine's own git fields are overwritten below to isolate what this suite checks
        subprocess.run([sys.executable, str(ROOT / 'scripts' / 'multicontext_experiment.py'),
                        '--model', str(d / 'model.rknn'), '--input', str(d / 'x.npy'),
                        '--reference', str(d / 'ref.npy'), '--requests', str(REQUESTS), '--warmup', str(WARMUP),
                        '--repeats', '2', '--out', str(cls.out)],
                       check=True, capture_output=True, env={**os.environ, 'PYTHONPATH': str(d / 'fake')},
                       timeout=300)
        run = json.loads((cls.out / 'run.json').read_text())
        run.update(git_commit='0' * 40, git_dirty=False)
        (cls.out / 'run.json').write_text(json.dumps(run))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def problems(self, mutate=None):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / 'run'
            shutil.copytree(self.out, d)
            if mutate:
                run = json.loads((d / 'run.json').read_text())
                rows = [json.loads(line) for line in (d / 'requests.jsonl').read_text().splitlines()]
                analysis = json.loads((d / 'analysis.json').read_text())
                mutate(run, rows, analysis)
                (d / 'run.json').write_text(json.dumps(run))
                (d / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
                (d / 'analysis.json').write_text(json.dumps(analysis))
            return engine.check_run_dir(d, analyze)

    def assertCaught(self, mutate, expect):
        found = self.problems(mutate)
        self.assertTrue(any(expect in m for m in found), found)

    def test_engine_output_conforms(self):
        self.assertEqual(self.problems(), [])

    def test_completion_before_submit(self):
        def m(run, rows, an):
            rows[3]['t_complete_ns'] = rows[3]['t_submit_ns'] - 1
        self.assertCaught(m, 't_complete_ns < t_submit_ns')

    def test_latency_not_from_its_timestamps(self):
        def m(run, rows, an):
            rows[3]['latency_us'] += 5.0
        self.assertCaught(m, 'latency_us')

    def test_duplicated_request(self):
        def m(run, rows, an):
            rows[2]['seq'] = rows[1]['seq']
        self.assertCaught(m, 'seq not exactly')

    def test_missing_context(self):
        def m(run, rows, an):
            rows[:] = [r for r in rows if not (r['arm'] == 'arm3_core0_core1' and r['context_id'].startswith('ctx1'))]
        self.assertCaught(m, 'contexts, 2 requested')

    def test_undeclared_timestamp_field(self):
        def m(run, rows, an):
            rows[0]['backend_t_start_us'] = 12
        self.assertCaught(m, 'backend_t_start_us not declared')

    def test_declared_backend_field_passes(self):
        def m(run, rows, an):
            run['clocks'] = {'engine': engine.engine_clock(),
                             'backend': {'namespace': 'ort_profiler', 'unit': 'us', 'sync': 'unsynchronized',
                                         'fields': ['backend_t_start_us']}}
            for r in rows:
                r['backend_t_start_us'] = 12
        self.assertEqual(self.problems(m), [])

    def test_field_in_two_namespaces(self):
        def m(run, rows, an):
            run['clocks'] = {'engine': engine.engine_clock(),
                             'backend': {'namespace': 'x', 'unit': 'ns', 'sync': 'unsynchronized',
                                         'fields': ['t_submit_ns']}}
        self.assertCaught(m, 'field t_submit_ns declared in')

    def test_analysis_not_reproducible(self):
        def m(run, rows, an):
            an['per_arm']['arm1_core0']['median_throughput_rps'] += 1
        self.assertCaught(m, 'not reproducible')

    def test_dirty_tree_and_coverage(self):
        def m(run, rows, an):
            run['git_dirty'] = True
            run['coverage'] = {'request_latency': 'host wall time'}
        found = self.problems(m)
        self.assertTrue(any('git_dirty' in x for x in found) and any('coverage map' in x for x in found), found)

    def test_correct_without_finite(self):
        def m(run, rows, an):
            rows[0]['finite'] = False
        self.assertCaught(m, 'correct=true but finite/shape_ok')


if __name__ == '__main__':
    unittest.main()


def fake_rknn(d):
    """The fake RKNNLite package and an RKNN-shaped input/reference in d;
    returns the environment that puts the fake on the engine's path."""
    (d / 'fake' / 'rknnlite').mkdir(parents=True, exist_ok=True)
    (d / 'fake' / 'rknnlite' / '__init__.py').write_text('')
    (d / 'fake' / 'rknnlite' / 'api.py').write_text(FAKE_RKNNLITE)
    (d / 'm.rknn').write_bytes(b'x')
    np.save(d / 'xr.npy', np.zeros((1, 3, 4, 4), np.float32))
    np.save(d / 'refr.npy', np.zeros((1, 4), np.float32))
    return {**os.environ, 'PYTHONPATH': str(d / 'fake')}


@unittest.skipUnless(hasattr(os, 'sched_getaffinity'), 'needs Linux')
class SecondBackend(unittest.TestCase):
    """#15: the same engine with ORT contexts, in both execution modes, with
    profiler timestamps in their own declared namespace; and the RKNN path's
    declarations (fake runtime)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        onnx_model(d / 'id.onnx', 1)
        np.save(d / 'x.npy', X)
        np.save(d / 'ref.npy', X)                                   # Identity: the reference is the input
        cls.runs = {}
        for mode in ('threads', 'processes'):
            out = d / f'ort_{mode}'
            cmd = [sys.executable, str(ROOT / 'scripts' / 'multicontext_experiment.py'), '--backend', 'ort',
                   '--backend-timestamps', '--model', str(d / 'id.onnx'), '--input', str(d / 'x.npy'),
                   '--reference', str(d / 'ref.npy'), '--atol', '0', '--rtol', '0', '--requests', '8',
                   '--warmup', '3', '--repeats', '2', '--out', str(out)] + (['--processes'] if mode == 'processes' else [])
            subprocess.run(cmd, check=True, capture_output=True, timeout=300)
            run = json.loads((out / 'run.json').read_text())
            run.update(git_commit='0' * 40, git_dirty=False)          # isolate from the test checkout's state
            (out / 'run.json').write_text(json.dumps(run))
            cls.runs[mode] = out
        env = fake_rknn(d)
        cls.rknn = d / 'rknn_threads'
        subprocess.run([sys.executable, str(ROOT / 'scripts' / 'multicontext_experiment.py'), '--model',
                        str(d / 'm.rknn'), '--input', str(d / 'xr.npy'), '--reference', str(d / 'refr.npy'),
                        '--requests', '4', '--warmup', '1', '--repeats', '1', '--out', str(cls.rknn)],
                       check=True, capture_output=True, env=env, timeout=300)
        run = json.loads((cls.rknn / 'run.json').read_text())
        run.update(git_commit='0' * 40, git_dirty=False)
        (cls.rknn / 'run.json').write_text(json.dumps(run))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def load(self, mode):
        out = self.runs[mode]
        return (json.loads((out / 'run.json').read_text()),
                [json.loads(line) for line in (out / 'requests.jsonl').read_text().splitlines()],
                json.loads((out / 'analysis.json').read_text()))

    def test_ort_artifacts_conform_in_both_modes(self):
        for mode, out in self.runs.items():
            self.assertEqual(engine.check_run_dir(out, analyze), [], mode)

    def test_backend_timestamps_declared_and_aligned(self):
        for mode in self.runs:
            run, rows, _ = self.load(mode)
            clocks = run['clocks']
            self.assertEqual(clocks['engine']['fields'], ['t_submit_ns', 't_complete_ns'])
            self.assertEqual((clocks['backend']['namespace'], clocks['backend']['scope'], clocks['backend']['unit'],
                              clocks['backend']['sync']), ('ort_profiler:<context_id>', 'context', 'us',
                                                           'unsynchronized'))
            by_ctx = {}
            for r in rows:
                self.assertGreater(r['backend_dur_us'], 0)
                by_ctx.setdefault((r['arm'], r['repeat'], r['context_id']), []).append(r)
            for ctx_rows in by_ctx.values():                         # call order within each context's clock
                ctx_rows.sort(key=lambda r: r['seq'])
                starts = [r['backend_t_start_us'] for r in ctx_rows]
                self.assertEqual(starts, sorted(starts), mode)

    def test_cross_domain_stamps_refused(self):
        _, rows, _ = self.load('threads')
        r = rows[0]
        with self.assertRaises(engine.CrossDomainError):
            engine.Stamp('engine', r['t_complete_ns']) - engine.Stamp(f"ort_profiler:{r['context_id']}",
                                                                       r['backend_t_start_us'], 'us')
        a, b = (engine.Stamp('ort_profiler:ctx0_core0', 5, 'us'), engine.Stamp('ort_profiler:ctx1_core1', 3, 'us'))
        with self.assertRaises(engine.CrossDomainError):            # two contexts' profilers: two epochs
            a - b

    def test_capabilities_rejected_not_assumed(self):
        for mode in self.runs:
            run, _, analysis = self.load(mode)
            for arm, contexts in run['capabilities']['per_arm_contexts'].items():
                for caps in contexts:
                    by = {c['name']: c for c in caps}
                    self.assertEqual(by['core_mask']['status'], 'rejected', (mode, arm))
                    self.assertEqual(by['backend_timestamps']['accepted'], 'ort_profiler')
            self.assertEqual({c['name']: c['status'] for c in run['capabilities']['run']},
                             {'cpu_affinity': 'not_requested', 'submission_mode': 'accepted',
                              'submission': 'accepted', 'engine_timestamps': 'accepted'})
            self.assertEqual(set(analysis['comparisons']['aa_consistency']), {'arm2_vs_arm1', 'arm4_vs_arm1',
                                                                             'arm5_vs_arm3'})
            self.assertIn('not engine time', analysis['backend_namespace']['label'])
            self.assertIn('NOT NPU performance', run['coverage']['npu_execution'])

    def test_rknn_declares_no_backend_clock_and_unknown_masks(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            env = fake_rknn(d)
            base = [sys.executable, str(ROOT / 'scripts' / 'multicontext_experiment.py'), '--model', str(d / 'm.rknn'),
                    '--input', str(d / 'xr.npy'), '--reference', str(d / 'refr.npy'), '--requests', '4', '--warmup', '1',
                    '--repeats', '1']
            refused = subprocess.run(base + ['--backend-timestamps', '--out', str(d / 'r0')], capture_output=True,
                                     text=True, env=env)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn('RKNNLite exposes no request timestamps', refused.stderr)
            worker = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'process_parallel_experiment.py'),
                                     '--worker', '--backend', 'rknn', '--backend-timestamps', '--model',
                                     str(d / 'm.rknn'), '--shard-dir', str(d)], capture_output=True, text=True,
                                    env=env)
            self.assertEqual(worker.returncode, 2)                     # the same clear refusal, not a crash
            self.assertIn('RKNNLite exposes no request timestamps', worker.stderr)
            top = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'process_parallel_experiment.py'),
                                  '--engine', 'python', '--backend-timestamps', '--model', str(d / 'm.rknn'),
                                  '--out', str(d / 'pp')], capture_output=True, text=True, env=env)
            self.assertEqual(top.returncode, 2)                        # refused before any worker is spawned
            self.assertFalse((d / 'pp').exists())
            subprocess.run(base + ['--out', str(d / 'r1')], check=True, capture_output=True, env=env, timeout=300)
            run = json.loads((d / 'r1' / 'run.json').read_text())
        self.assertEqual((run['clocks']['backend']['sync'], run['clocks']['backend']['fields']), ('unavailable', []))
        statuses = {c['status'] for ctxs in run['capabilities']['per_arm_contexts'].values()
                    for caps in ctxs for c in caps if c['name'] == 'core_mask'}
        self.assertEqual(statuses, {'unknown'})
        self.assertEqual(run['schema_version'], 'multicontext-0.5')

    def test_promotion_checklist_on_both_backends(self):
        report = engine.promotion([self.rknn, *self.runs.values()], analyze)
        verdict = {k: v['pass'] for k, v in report['items'].items()}
        self.assertEqual(verdict, {'1_timestamps_unambiguous_both_backends': True,
                                   '2_cross_domain_prevented_by_metadata': True,
                                   '3_event_boundaries_blocking_and_nonblocking': False,
                                   '4_conformance_both_backends': True})
        self.assertFalse(report['promote'])                          # v0.1 has no non-blocking submission
        self.assertFalse(report['items']['3_event_boundaries_blocking_and_nonblocking']['detail']['nonblocking_present'])
        decl = {r['backend'] + '/' + r['mode']: r for r in report['runs']}
        self.assertEqual(decl['rknn/threads']['core_mask_status'], ['unknown'])
        self.assertEqual(decl['rknn/threads']['backend_clock_sync'], 'unavailable')
        self.assertEqual(decl['ort/processes']['core_mask_status'], ['rejected'])
        self.assertEqual(decl['ort/processes']['backend_timestamps_status'], ['accepted'])
        self.assertTrue(decl['ort/processes']['backend_times_complete_and_ordered'])
        self.assertEqual(decl['ort/processes']['worker_clocks'], ['clock_gettime(CLOCK_MONOTONIC)'])
        self.assertEqual(decl['ort/processes']['workers'], 7 * 2)        # 7 contexts x 2 repeats

    def test_promotion_needs_both_backends(self):
        report = engine.promotion(list(self.runs.values()), analyze)  # ORT only
        self.assertFalse(report['items']['1_timestamps_unambiguous_both_backends']['pass'])
        self.assertFalse(report['items']['4_conformance_both_backends']['pass'])
