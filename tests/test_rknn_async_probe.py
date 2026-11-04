"""rknn_async_probe (#21 phase 1) against a fake RKNNLite whose inference()
mirrors the vendor wrapper as observed on the board (set_inputs ->
run(get_frame_id) -> get_outputs; with get_frame_id the list ends with the
get_outputs frame id, then run()'s): the probe must recover the configured
pipeline depth, frame-id pairing and flush cost, and say NO-OP for depth 0."""
import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import rknn_async_probe as P  # noqa: E402


def model(x):
    return np.asarray(x, np.float32).reshape(-1)[:4].reshape(1, 4, 1, 1) * 10


class Runtime:
    """depth 0 = synchronous; depth d = get_outputs returns the frame submitted d calls earlier."""
    def __init__(self, async_mode, depth, ids):
        self.depth = depth if async_mode else 0
        self.ids = ids   # False: every id is 0, as RKNNLite 2.3.2 reported on the board
        self.queue, self.next_id, self.x, self.out_id = deque(), 1, None, 0

    def set_inputs(self, inputs, data_type, data_format, inputs_pass_through=None):
        self.x = inputs[0]

    def run(self, get_frame_id):
        fid = self.next_id if self.ids else 0
        self.queue.append((fid, model(self.x)))
        self.next_id += 1
        return 0, fid

    def get_outputs(self, get_frame_id):
        out_id, out = (self.queue.popleft() if len(self.queue) > self.depth
                       else (0, np.zeros((1, 4, 1, 1), np.float32)))
        return [out, out_id] if get_frame_id else [out]


def fake(depth, wrappable=True, ids=True):
    class RKNNLite:
        NPU_CORE_AUTO, NPU_CORE_0, NPU_CORE_1, NPU_CORE_0_1 = 0, 1, 2, 3
        init_kwargs = []

        def load_rknn(self, path):
            return 0

        def init_runtime(self, **kw):
            type(self).init_kwargs.append(kw)
            rt = Runtime(kw.get('async_mode', False), depth, ids)
            self.rknn_runtime = rt if wrappable else Sealed(rt)
            return 0

        def inference(self, inputs, data_type=None, data_format=None, inputs_pass_through=None, get_frame_id=False):
            r = self.rknn_runtime
            r.set_inputs(inputs, data_type, data_format)
            ret = r.run(get_frame_id)
            outs = r.get_outputs(get_frame_id)
            return outs + [ret[1]] if get_frame_id else outs   # the vendor wrapper appends run()'s id

        def release(self):
            pass
    return RKNNLite


class Sealed:
    """Like a compiled extension type: methods cannot be replaced on the instance."""
    __slots__ = ('_rt',)

    def __init__(self, rt):
        object.__setattr__(self, '_rt', rt)

    def set_inputs(self, *a):
        return self._rt.set_inputs(*a)

    def run(self, g):
        return self._rt.run(g)

    def get_outputs(self, g):
        return self._rt.get_outputs(g)


K = 8
BASE = np.random.default_rng(0).standard_normal((1, 3, 4, 4)).astype(np.float32)


def run(depth, **kw):
    return P.probe(fake(depth, **kw), 'm.rknn', BASE, model(BASE), k=K, seed=1, flush_calls=3)


class Helpers(unittest.TestCase):
    def test_inputs_distinct_and_base_first(self):
        xs = P.make_inputs(BASE, 4, 3)
        self.assertEqual(len(xs), 5)
        np.testing.assert_array_equal(xs[0], BASE)
        self.assertEqual(P.ambiguous_pairs([model(x).reshape(-1) for x in xs]), [])

    def test_match_is_exact_and_tolerance_ambiguity_is_counted(self):
        refs = [np.array([1., 2.]), np.array([1., 2.0001]), np.array([1., 2.])]
        self.assertEqual(P.match([1., 2.], refs), [0, 2])
        self.assertEqual(P.match([1., 2.0001], refs), [1])
        self.assertEqual(P.match([np.nan, 2.], refs), [])
        self.assertEqual(P.ambiguous_pairs(refs), [(0, 2)])
        self.assertEqual(P.tolerance_ambiguous_pairs(refs, 2e-3, .05), 3)

    def test_split_frame_ids(self):
        out, ids = P.split_frame_ids([np.zeros(1), 0, 0], True)
        self.assertEqual((len(out), ids), (1, [0, 0]))
        self.assertEqual(P.split_frame_ids([np.zeros(1), np.ones(1), 3, 7], True)[1], [3, 7])
        self.assertEqual(P.split_frame_ids([np.zeros(1)], False)[1], None)
        self.assertEqual(P.split_frame_ids(None, True), (None, None))

    def test_describe_none_and_zeros(self):
        self.assertEqual(P.describe(None), {'kind': 'none'})
        self.assertTrue(P.describe([np.zeros((1, 4))])['all_zero'])


class Probe(unittest.TestCase):
    def test_depth_one_is_lagged_pipeline(self):
        r = run(1)
        self.assertEqual(r['verdict'], 'LAGGED PIPELINE (depth 1)')
        self.assertTrue(r['stored_reference_match'])
        self.assertTrue(r['sync_control_depth_0'])
        s = r['summaries']['async_frame_id']
        self.assertTrue(s['first_call']['all_zero'])
        self.assertEqual(s['first_call']['matches'], [])
        self.assertEqual(s['lags'], {1: K - 1})
        # run ids name the submitted frame, output ids the returned one (both 1-based in the fake)
        self.assertEqual(s['run_frame_id_minus_call_index'], {1: K + 3})
        self.assertEqual(s['output_frame_id_minus_output_index'], {1: K})
        self.assertEqual(s['flush']['extra_calls_needed'], 1)
        self.assertEqual(len(s['flush']['extra_call_wall_ns']), 1)
        self.assertEqual(s['wall_us_calls_1_to_k-1']['n'], K - 1)
        self.assertEqual(s['run_us_calls_1_to_k-1']['n'], K - 1)

    def test_depth_zero_is_no_op(self):
        r = run(0)
        self.assertEqual(r['verdict'], "NO-OP (each call returns its own input's output)")
        self.assertEqual(r['summaries']['async_frame_id']['flush']['extra_calls_needed'], 0)

    def test_board_shape_all_zero_ids(self):
        r = run(0, ids=False)
        self.assertEqual(r['verdict'], "NO-OP (each call returns its own input's output)")
        for name in ('sync_frame_id', 'async_frame_id'):
            s = r['summaries'][name]
            self.assertEqual((s['distinct_frame_ids'], s['n_distinct_frame_ids']), ([0], 1))
            self.assertEqual(s['first_call']['frame_ids'], [0, 0])

    def test_depth_two(self):
        s = run(2)['summaries']['async_frame_id_gap']
        self.assertEqual(s['depth'], 2)
        self.assertEqual(s['unattributed_probe_calls'], [0, 1])
        self.assertEqual(s['flush']['extra_calls_needed'], 2)

    def test_core_mask_and_async_reach_init_runtime(self):
        cls = fake(1)
        P.probe(cls, 'm.rknn', BASE, model(BASE), k=K, seed=1)
        self.assertIn({'async_mode': True, 'core_mask': cls.NPU_CORE_0}, cls.init_kwargs)
        self.assertIn({'async_mode': False, 'core_mask': cls.NPU_CORE_0}, cls.init_kwargs)

    def test_unwrappable_runtime_is_recorded_not_fatal(self):
        r = run(1, wrappable=False)
        p = r['passes']['async_frame_id']['phase_split']
        self.assertFalse(p['available'])
        self.assertIn('cannot wrap', p['note'])
        self.assertEqual(r['summaries']['async_frame_id']['run_us_calls_1_to_k-1'], {'n': 0})
        self.assertEqual(r['verdict'], 'LAGGED PIPELINE (depth 1)')

    def test_mixed_passes_are_inconsistent(self):
        a = {'ran': True, 'depth': 1}
        b = {'ran': True, 'depth': None}
        self.assertTrue(P.verdict([a, b]).startswith('INCONSISTENT'))


if __name__ == '__main__':
    unittest.main()
