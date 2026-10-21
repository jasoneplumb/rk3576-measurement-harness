"""KWS Stage 3 timed pipeline (issue #3): subset selection, cpu-list parsing,
contract F's tolerance derivation and per-call check, the timed boundaries,
and the latency summaries."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from mfcc import MfccFrontEnd, SAMPLE_RATE
from corpus_eval import per_clip
from pipeline_eval import (STAGES, contract_f, derive_feature_tolerance, parse_cpu_list,
                           ranges_disjoint, select_subset, stage_split, summarize, timed_pipeline,
                           wrong_front_ends)
from test_kws_corpus import wav_bytes


class TestSubset(unittest.TestCase):
    def test_seeded_sorted_unique(self):
        s = select_subset(1000)
        self.assertEqual((len(s), len(set(s))), (100, 100))
        self.assertEqual(s, sorted(s))
        self.assertTrue(all(0 <= i < 1000 for i in s))
        self.assertEqual(s, select_subset(1000))
        self.assertNotEqual(s, select_subset(1000, seed=4))

    def test_rejects_bad_size(self):
        for k in (0, 11):
            with self.assertRaises(ValueError):
                select_subset(10, k)


class TestCpuList(unittest.TestCase):
    def test_kernel_format(self):
        self.assertEqual(parse_cpu_list('0-3'), [0, 1, 2, 3])
        self.assertEqual(parse_cpu_list(' 4-7\n'), [4, 5, 6, 7])
        self.assertEqual(parse_cpu_list('0,2-3,6'), [0, 2, 3, 6])

    def test_rejects_reversed_range(self):
        with self.assertRaises(ValueError):
            parse_cpu_list('3-1')


class TestFeatureTolerance(unittest.TestCase):
    def setUp(self):
        self.tf64 = np.random.RandomState(0).normal(size=(4, 1, 2, 3))
        self.tf32 = self.tf64.astype(np.float32)
        self.tf32[0, 0, 1, 2] += 0.03     # held-out clip 0: must not set the scale

    def test_scale_comes_from_derivation_clips_only(self):
        t = derive_feature_tolerance(self.tf32, self.tf64, [1, 2, 3], int8_scale=0.5)
        dev = np.abs(self.tf32[1:].astype(np.float64) - self.tf64[1:]).max()
        self.assertEqual(t['scale'], dev)
        self.assertGreaterEqual(t['atol'], 4 * dev)
        self.assertLess(t['atol'], 4 * dev * 2)        # rounded up to one significant figure
        self.assertEqual(t['rtol'], 0.0)
        self.assertEqual(t['derivation_clips'], 3)
        self.assertIn(t['scale_at']['corpus_index'], (1, 2, 3))

    def test_refuses_atol_coarser_than_a_tenth_of_the_int8_step(self):
        with self.assertRaises(SystemExit):
            derive_feature_tolerance(self.tf32, self.tf64, [0, 1], int8_scale=0.5)


class TestContractF(unittest.TestCase):
    def test_pass_fail_and_malformed(self):
        ref = np.zeros((1, 1, 2, 2), np.float32)
        self.assertTrue(contract_f(ref + 0.001, ref, 0.002)['pass'])
        r = contract_f(ref + 0.003, ref, 0.002)
        self.assertFalse(r['pass'])
        self.assertAlmostEqual(r['error_over_atol'], 1.5, places=4)
        bad = ref.copy()
        bad[0, 0, 0, 0] = np.nan
        self.assertFalse(contract_f(bad, ref, 0.002)['pass'])
        short = contract_f(np.zeros(3), ref, 0.002)
        self.assertFalse(short['pass'] or short['shape_ok'])
        self.assertIsNone(short['error_over_atol'])


class TestWrongFrontEnds(unittest.TestCase):
    def test_each_variant_changes_the_features(self):
        s = np.random.RandomState(1).randint(-2000, 1000, SAMPLE_RATE).astype(np.int16)  # |min| > max
        exact = MfccFrontEnd()(s)
        for name, front in wrong_front_ends().items():
            x = front(s)
            self.assertEqual(x.shape, exact.shape, name)
            self.assertGreater(np.abs(x - exact).max(), 0.002, name)

    def test_max_abs_variant_is_exact_when_max_dominates(self):
        s = np.random.RandomState(1).randint(-1000, 2000, SAMPLE_RATE).astype(np.int16)
        s[0] = 3000
        np.testing.assert_array_equal(wrong_front_ends()['max_abs_normalization'](s), MfccFrontEnd()(s))


class FakeBackend:
    def __init__(self):
        self.inputs = []

    def infer(self, x):
        self.inputs.append(x)
        return np.arange(12, dtype=np.float32).reshape(1, 12)


class TestTimedPipeline(unittest.TestCase):
    def test_boundaries_and_outputs(self):
        raw = wav_bytes(np.arange(1, SAMPLE_RATE // 4, dtype=np.int16))
        front, backend = MfccFrontEnd(), FakeBackend()
        durations, x, flat, top = timed_pipeline(front, backend, raw)
        self.assertEqual(tuple(durations), STAGES)
        self.assertAlmostEqual(durations['total_us'],
                               sum(v for k, v in durations.items() if k != 'total_us'), places=6)
        self.assertTrue(all(v >= 0 for v in durations.values()))
        self.assertIs(backend.inputs[0], x)               # the features go to the call unchanged
        self.assertEqual((x.shape, x.dtype), ((1, 1, 49, 10), np.float32))
        self.assertEqual((flat.shape, top), ((12,), 11))


class TestSummaries(unittest.TestCase):
    def test_stage_split_shares(self):
        rows = [{'decode_us': 1, 'preprocess_us': 1, 'mfcc_us': 4, 'inference_us': 2, 'postprocess_us': 0,
                 'total_us': 8}] * 3
        s = stage_split(rows)
        self.assertEqual(s['mfcc_us']['median_us'], 4.0)
        self.assertEqual((s['mfcc_share_of_total_median'], s['inference_share_of_total_median']), (0.5, 0.25))

    def test_ranges_disjoint(self):
        self.assertTrue(ranges_disjoint([1, 2], [3, 4]))
        self.assertTrue(ranges_disjoint([5], [3, 4]))
        self.assertFalse(ranges_disjoint([1, 3], [2, 4]))
        self.assertFalse(ranges_disjoint([1, 3], [3, 4]))

    def test_clip_passes_only_if_every_call_passes(self):
        ratios = [[0.1, 0.2], [0.3, 2.0]]       # [calls][clips]
        ev = per_clip(ratios, lambda i, r: {'pass': r <= 1, 'r': r})
        self.assertEqual([e['pass'] for e in ev], [True, False])
        rows = [{'corpus_index': '7', 'clip_id': 'a.wav'}, {'corpus_index': '9', 'clip_id': 'b.wav'}]
        s = summarize(ev, 'r', rows)
        self.assertEqual(s['clips_pass']['k'], 1)
        self.assertEqual(s['failed'], [{'subset_index': 1, 'corpus_index': 9, 'clip_id': 'b.wav'}])
        self.assertEqual(s['max_r']['max'], 2.0)


if __name__ == '__main__':
    unittest.main()
