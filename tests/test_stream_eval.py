"""KWS Stage 4 streaming pipeline (issue #3): stream construction, the ring
buffer, the window schedule, the detector (smoothing, threshold, refractory),
event matching and the latency ledger, and the rate statistics."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from stream_eval import (HOP, KEYWORDS, WINDOW, Detector, RingBuffer, anatomy_summary, check_layout, choose,
                         detect, exact_cuts, gate, keyword_score, layout, ledger, miss_anatomy, noise_sections,
                         overlaps, poisson_interval,
                         rate_per_hour, refractory_exposed, score_ledger, speaker_of, split_half,
                         window_ends)

W = WINDOW


def probs(k, p):
    """A 12-class posterior with mass p on class k, the rest spread evenly."""
    v = np.full(12, (1 - p) / 11)
    v[k] = p
    return v


def segment(i, kind, start, samples, label=0):
    return {'segment': i, 'kind': kind, 'label': label, 'label_name': 'x', 'source': f's{i}',
            'stream_start': start, 'stream_end': start + samples, 'samples': samples}


def stream(*parts):
    """[(kind, samples, label)] -> contiguous segments."""
    out, pos = [], 0
    for i, (kind, n, label) in enumerate(parts):
        out.append(segment(i, kind, pos, n, label))
        pos += n
    return out


class TestConstruction(unittest.TestCase):
    def test_speaker(self):
        self.assertEqual(speaker_of('down/3659fc1c_nohash_1.wav'), '3659fc1c')
        self.assertEqual(speaker_of('_unknown_/one_8fe52b97_nohash_0.wav.wav'), '8fe52b97')
        with self.assertRaises(ValueError):
            speaker_of('_silence_/4664.wav')

    def test_split_half_is_seeded_partition(self):
        a, b = split_half(range(11), np.random.RandomState(4))
        self.assertEqual(sorted(a + b), list(range(11)))
        self.assertEqual((len(a), len(b)), (5, 6))
        self.assertEqual((a, b), split_half(range(11), np.random.RandomState(4)))

    def test_noise_sections_cover_without_short_pieces(self):
        for n in (W, 2 * W, 5 * W + 7, 61 * W + 123):
            s = noise_sections(n, np.random.RandomState(0))
            self.assertEqual((s[0][0], s[-1][1]), (0, n))
            self.assertTrue(all(a[1] == b[0] for a, b in zip(s, s[1:])))
            self.assertTrue(all(e - b >= W for b, e in s))
            self.assertTrue(all(e - b < 5 * W // 2 for b, e in s))
        with self.assertRaises(ValueError):
            noise_sections(W - 1, np.random.RandomState(0))

    def test_layout_gaps_and_offsets(self):
        words = [{'kind': 'positive', 'samples': W, 'id': i} for i in range(5)]
        fillers = [{'kind': 'noise', 'samples': W + i, 'id': 10 + i} for i in range(9)]
        segs = layout(words, fillers, np.random.RandomState(1))
        self.assertEqual(len(segs), 14)
        self.assertEqual(sorted(s['id'] for s in segs), list(range(5)) + list(range(10, 19)))
        self.assertTrue(all(a['stream_end'] == b['stream_start'] for a, b in zip(segs, segs[1:])))
        self.assertNotEqual(segs[0]['kind'], 'positive')
        self.assertNotEqual(segs[-1]['kind'], 'positive')
        check_layout(segs)
        with self.assertRaises(ValueError):
            layout(words, fillers[:5], np.random.RandomState(1))

    def test_check_layout_rejects_short_gap(self):
        with self.assertRaises(ValueError):
            check_layout(stream(('noise', W, 10), ('positive', W, 0), ('silence', W - 1, 10),
                                ('negative', W, 11), ('noise', W, 10)))
        with self.assertRaises(ValueError):
            check_layout(stream(('noise', W, 10), ('positive', W, 0)))

    def test_exact_cuts(self):
        rng = np.random.RandomState(0)
        src = {'a': rng.randint(-999, 999, 5000).astype(np.int16), 'b': rng.randint(-999, 999, 3000).astype(np.int16)}
        clips = {'cut': src['b'][1200:1500].copy(), 'scaled': (src['a'][100:400] // 2).astype(np.int16),
                 'other': rng.randint(-999, 999, 300).astype(np.int16)}
        self.assertEqual(exact_cuts(clips, src), [('cut', 'b', 1200)])


class TestRingBuffer(unittest.TestCase):
    def test_latest_matches_stream_tail(self):
        x = np.arange(1, 200, dtype=np.int16)
        ring, pushed = RingBuffer(32), 0
        for n in (5, 7, 32, 1, 40, 3, 11):
            ring.push(x[pushed:pushed + n])
            pushed += n
            for k in (1, min(pushed, 32)):
                np.testing.assert_array_equal(ring.latest(k), x[pushed - k:pushed])
        self.assertEqual(ring.count, pushed)

    def test_latest_is_a_copy(self):
        ring = RingBuffer(4)
        ring.push([1, 2, 3, 4])
        w = ring.latest(4)
        ring.push([9])
        np.testing.assert_array_equal(w, [1, 2, 3, 4])

    def test_refuses_more_than_held(self):
        ring = RingBuffer(8)
        ring.push([1, 2, 3])
        for n in (0, 4, 9):
            with self.assertRaises(ValueError):
                ring.latest(n)


class TestWindowSchedule(unittest.TestCase):
    def test_ends(self):
        self.assertEqual(window_ends(W - 1), [])
        self.assertEqual(window_ends(W), [W])
        self.assertEqual(window_ends(W + 2 * HOP + HOP - 1), [W, W + HOP, W + 2 * HOP])
        self.assertEqual(HOP * 25, W)
        with self.assertRaises(ValueError):
            window_ends(10 * W, W, 3 * HOP)


class TestDetector(unittest.TestCase):
    def test_keyword_score_ignores_silence_and_unknown(self):
        score, cls = keyword_score([probs(10, 0.9), probs(10, 0.9)])
        self.assertLess(score, 0.1)
        self.assertLess(cls, len(KEYWORDS))
        score, cls = keyword_score([probs(3, 0.9), probs(3, 0.5)])
        self.assertAlmostEqual(score, 0.7)
        self.assertEqual(cls, 3)

    def test_gate(self):
        self.assertEqual(gate(100, 0.9, None, 0.8, 50), ('decision', True))
        self.assertEqual(gate(100, 0.7, None, 0.8, 50), ('armed', False))
        self.assertEqual(gate(100, 0.9, 60, 0.8, 50), ('refractory', False))
        self.assertEqual(gate(110, 0.9, 60, 0.8, 50), ('decision', True))
        self.assertEqual(gate(100, 0.8, None, 0.8, 0), ('decision', True))   # threshold is inclusive

    def test_smoothing_fills_before_scoring(self):
        d = Detector(3, 0.5, 0)
        self.assertEqual(d.update(1, probs(0, 1.0))[2:], ('filling', False))
        self.assertEqual(d.update(2, probs(0, 1.0))[2:], ('filling', False))
        self.assertEqual(d.update(3, probs(0, 1.0))[2:], ('decision', True))

    def test_smoothing_averages(self):
        d = Detector(2, 0.75, 0)
        d.update(1, probs(4, 0.6))
        score, cls, state, fire = d.update(2, probs(4, 0.8))
        self.assertAlmostEqual(score, 0.7)
        self.assertEqual((cls, state, fire), (4, 'armed', False))
        score, _, _, fire = d.update(3, probs(4, 0.9))
        self.assertAlmostEqual(score, 0.85)
        self.assertTrue(fire)

    def test_refractory_suppresses_any_class(self):
        d = Detector(1, 0.5, 100)
        self.assertTrue(d.update(10, probs(1, 0.9))[3])
        self.assertEqual(d.update(60, probs(2, 0.9))[2:], ('refractory', False))
        self.assertEqual(d.update(109, probs(2, 0.9))[2:], ('refractory', False))
        self.assertTrue(d.update(110, probs(2, 0.9))[3])

    def test_undefined_window_clears_history(self):
        d = Detector(2, 0.5, 0)
        d.update(1, probs(0, 1.0))
        self.assertEqual(d.update(2, None), (None, None, 'undefined', False))
        self.assertEqual(d.update(3, probs(0, 1.0))[2], 'filling')
        self.assertEqual(d.update(4, probs(0, 1.0))[2], 'decision')

    def test_detect_replays_online(self):
        rng = np.random.RandomState(0)
        ps = [None if i == 7 else rng.dirichlet(np.full(12, 0.3)) for i in range(60)]
        params = {'smoothing_windows': 2, 'threshold': 0.4, 'refractory_samples': 3 * HOP}
        ends = [W + i * HOP for i in range(60)]
        states, decisions = detect(ends, ps, params)
        d, online = Detector(2, 0.4, 3 * HOP), []
        for e, p in zip(ends, ps):
            score, cls, state, fire = d.update(e, p)
            if fire:
                online.append((e, cls, score))
        self.assertEqual(online, decisions)
        self.assertEqual(states[7], 'undefined')
        self.assertTrue(all(b[0] - a[0] >= 3 * HOP for a, b in zip(decisions, decisions[1:])))

    def test_rejects_bad_parameters(self):
        for args in ((0, 0.5, 0), (1, 0.0, 0), (1, 1.5, 0), (1, 0.5, -1)):
            with self.assertRaises(ValueError):
                Detector(*args)


class TestLedger(unittest.TestCase):
    def setUp(self):
        # noise | yes(9) | silence | no(3) | noise | unknown | noise | yes(9) | silence
        self.segs = stream(('noise', W, 10), ('positive', W, 9), ('silence', W, 10), ('positive', W, 3),
                           ('noise', 2 * W, 10), ('negative', W, 11), ('noise', W, 10), ('positive', W, 9),
                           ('silence', W, 10))
        check_layout(self.segs)

    def test_overlaps(self):
        self.assertFalse(overlaps(100, 100, 200, 50))     # window ends at the onset: no event sample yet
        self.assertTrue(overlaps(101, 100, 200, 50))
        self.assertTrue(overlaps(249, 100, 200, 50))
        self.assertFalse(overlaps(250, 100, 200, 50))     # window starts at the event's end

    def test_outcomes(self):
        yes1, no, neg, yes2 = W, 3 * W, 6 * W, 8 * W
        decisions = [(yes1 + W // 2, 9, 0.9),        # hit, latency W/2
                     (yes1 + W + W // 2, 9, 0.9),    # same event again: duplicate
                     (no + W // 4, 9, 0.9),          # wrong class during "no"
                     (no + W // 2, 3, 0.9),          # then the hit
                     (5 * W + W // 2, 0, 0.9),       # noise only: filler
                     (neg + 10, 2, 0.9)]             # unknown word: negative_word
        events, out = ledger(decisions, self.segs)
        self.assertEqual([d['outcome'] for d in out],
                         ['hit', 'duplicate', 'wrong_class', 'hit', 'filler', 'negative_word'])
        self.assertEqual(out[4]['filler_kind'], 'noise')
        lat = {e['segment']: e['latency_samples'] for e in events}
        self.assertEqual(lat, {1: W // 2, 3: W // 2, 5: None, 7: None})
        s = score_ledger(events, out, 10 * W / 16000)
        self.assertEqual((s['positives'], s['hits'], s['misses']['k']), (3, 2, 1))
        self.assertEqual(s['missed_segments'], [7])
        self.assertEqual(s['false_activations']['count'], 4)
        self.assertEqual(s['false_activations_by_kind'],
                         {'duplicate': 1, 'filler_noise': 1, 'negative_word': 1, 'wrong_class': 1})
        self.assertAlmostEqual(s['latency_onset_to_decision']['median_s'], 0.5)
        self.assertAlmostEqual(s['latency_clip_end_to_decision']['median_s'], -0.5)

    def test_refractory_exposure(self):
        # a decision at 1.5 W with a 2 W refractory reaches into "no" (3 W..4 W), not the second "yes"
        events, out = ledger([(W + W // 2, 9, 0.9)], self.segs)
        self.assertEqual(refractory_exposed(events, out, 2 * W), [3])
        self.assertEqual(refractory_exposed(events, out, 3 * W // 2), [])     # ends exactly at the onset
        s = score_ledger(events, out, 10 * W / 16000, 2 * W)
        self.assertEqual(s['refractory_exposed'], {'hits': 0, 'misses': 1})
        self.assertNotIn('refractory_exposed', score_ledger(events, out, 1.0))

    def anatomy(self, spans, refractory):
        """spans: [(lo, hi, class)]: windows ending in (lo, hi] carry 0.99 on class; others silence."""
        ends = list(range(W, 10 * W + 1, HOP))
        ps = [next((probs(k, 0.99) for lo, hi, k in spans if lo < e <= hi), probs(10, 0.95)) for e in ends]
        params = {'smoothing_windows': 1, 'threshold': 0.85, 'refractory_samples': refractory}
        states, decisions = detect(ends, ps, params)
        events, out = ledger(decisions, self.segs)
        return {r['segment']: r for r in miss_anatomy(events, out, ends, ps, states, params)}

    def test_miss_causes(self):
        a = self.anatomy([(3 * W // 2, 2 * W, 9), (7 * W // 2, 4 * W, 9)], W // 2)
        self.assertTrue(a[1]['hit'] and a[1]['aligned_top1_correct'])
        self.assertEqual((a[3]['cause'], a[3]['aligned_top1']), ('wrong_class_fired', 9))
        self.assertEqual(a[7]['cause'], 'below_threshold')
        self.assertAlmostEqual(a[7]['max_true_class_score'], 0.05 / 11)
        s = anatomy_summary(list(a.values()))
        self.assertEqual(s['misses_by_cause'], {'below_threshold': 1, 'wrong_class_fired': 1})
        self.assertEqual(s['positives_aligned_window_top1_correct']['k'], 1)

    def test_refractory_cause(self):
        a = self.anatomy([(3 * W // 2, 2 * W, 9), (7 * W // 2, 4 * W, 3)], 3 * W)
        self.assertTrue(a[1]['hit'])
        self.assertEqual(a[3]['cause'], 'refractory')
        self.assertTrue(a[3]['aligned_top1_correct'])

    def test_late_decision_is_not_a_hit(self):
        # the window ending one window after the clip's end no longer holds any of it
        events, out = ledger([(2 * W + W, 9, 0.9)], self.segs)
        self.assertEqual(out[0]['outcome'], 'filler')
        self.assertEqual(out[0]['filler_kind'], 'silence')
        self.assertIsNone(events[0]['latency_samples'])

    def test_filler_kind_is_the_window_majority(self):
        segs = stream(('noise', W, 10), ('silence', W, 10), ('positive', W, 0), ('noise', W, 10))
        _, out = ledger([(W + W // 4, 5, 0.9)], segs)
        self.assertEqual(out[0]['filler_kind'], 'noise')
        _, out = ledger([(W + 3 * W // 4, 5, 0.9)], segs)
        self.assertEqual(out[0]['filler_kind'], 'silence')

    def test_rejects_ambiguous_layout(self):
        segs = stream(('noise', W, 10), ('positive', W, 0), ('silence', W // 2, 10), ('positive', W, 0),
                      ('noise', W, 10))
        with self.assertRaises(ValueError):
            ledger([(2 * W + W // 2 + 10, 0, 0.9)], segs)


class TestStatistics(unittest.TestCase):
    def test_poisson_interval_garwood(self):
        lo, hi = poisson_interval(0)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, -math.log(0.025), places=6)
        for k, want in ((1, (0.0253, 5.5716)), (5, (1.6235, 11.6683)), (10, (4.7954, 18.3904))):
            lo, hi = poisson_interval(k)
            self.assertAlmostEqual(lo, want[0], places=3)
            self.assertAlmostEqual(hi, want[1], places=3)

    def test_rate_per_hour(self):
        r = rate_per_hour(3, 1800)
        self.assertEqual((r['count'], r['hours'], r['per_hour']), (3, 0.5, 6.0))
        lo, hi = poisson_interval(3)
        self.assertEqual(r['poisson95_per_hour'], [2 * lo, 2 * hi])

    def test_choose_objective_and_ties(self):
        base = {'smoothing_windows': 3, 'threshold': 0.8, 'refractory_s': 1.0, 'median_latency_s': 0.8}
        rs = [{**base, 'misses': 5, 'false_activations': 1},
              {**base, 'misses': 2, 'false_activations': 3, 'threshold': 0.7},
              {**base, 'misses': 3, 'false_activations': 2, 'threshold': 0.9},
              {**base, 'misses': 1, 'false_activations': 4, 'median_latency_s': 0.6, 'smoothing_windows': 2}]
        self.assertEqual(choose(rs)['smoothing_windows'], 2)       # 5 errors each: lowest latency wins
        rs[3]['median_latency_s'] = 0.8
        self.assertEqual(choose(rs)['threshold'], 0.9)             # then the higher threshold
        rs = [{**base, 'misses': 0, 'false_activations': 0, 'refractory_s': r} for r in (0.5, 2.0)]
        self.assertEqual(choose(rs)['refractory_s'], 2.0)


if __name__ == '__main__':
    unittest.main()
