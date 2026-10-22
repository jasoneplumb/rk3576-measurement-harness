"""KWS Stage 4b addendum (issue #3): the silent-channel probe checks, on
synthetic captures of a bursty reference: a faithful channel, the
time-compressed captures the ES8388 SAI produced with a 1-channel side, a
truncated tail, silent windows, and the envelope correlation."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

from loopback_probe import (WINDOW_MIN_CORRELATION, check, envelope_time_scale, levels, pearson_lags, rms_envelope,
                            window_correlations, xruns)

RATE = 16000


def bursty(seconds=4.0, seed=5):
    """Seeded noise gated by 50-400 ms bursts and gaps (an envelope to match),
    as int16."""
    rng = np.random.RandomState(seed)
    n = int(seconds * RATE)
    gate, i, on = np.zeros(n), 0, True
    while i < n:
        k = int(rng.uniform(0.05, 0.4) * RATE)
        gate[i:i + k] = rng.uniform(0.2, 1.0) if on else 0.0
        i, on = i + k, not on
    return np.clip(8000 * gate * rng.randn(n), -32768, 32767).astype(np.int16)


def captured(x, lead=0.3, tail=1.0):
    return np.concatenate([np.zeros(int(lead * RATE), np.int16), x, np.zeros(int(tail * RATE), np.int16)])


def compressed(x, s):
    """x played s times faster (sample-index resampling, as a channel that
    consumes s samples per frame)."""
    return np.interp(np.arange(int(len(x) / s)) * s, np.arange(len(x)), x).astype(np.int16)


class Envelope(unittest.TestCase):
    def test_rms_envelope(self):
        e = rms_envelope([3, -3, 4, 4, 1], 2)
        np.testing.assert_allclose(e, [3.0, 4.0])

    def test_pearson_lags_matches_direct(self):
        rng = np.random.RandomState(1)
        r, c = rng.rand(20), rng.rand(50)
        direct = [np.corrcoef(r, c[k:k + 20])[0, 1] for k in range(31)]
        np.testing.assert_allclose(pearson_lags(r, c), direct, atol=1e-12)
        self.assertEqual(len(pearson_lags(c, r)), 0)

    def test_time_scale_of_compressed_captures(self):
        ref = bursty()
        for s in (1.0, 1.5, 2.0):
            est = envelope_time_scale(ref, captured(compressed(ref, s), tail=4.0), RATE)
            self.assertAlmostEqual(est['scale'], s, delta=0.006)
            self.assertGreater(est['score'], 0.95)


class Check(unittest.TestCase):
    def test_faithful_channel(self):
        ref = bursty()
        c = check(ref, captured(ref), RATE)
        self.assertTrue(c['faithful'])
        self.assertEqual(c['lag_samples'], int(0.3 * RATE))
        self.assertEqual(c['exactness']['identical_fraction'], 1.0)
        self.assertEqual(c['window_correlation']['below_threshold'], 0)

    def test_gain_and_noise_stay_faithful_but_not_identical(self):
        ref = bursty()
        noisy = 0.5 * captured(ref) + np.random.RandomState(2).randn(len(captured(ref))) * 2
        c = check(ref, noisy.astype(np.int16), RATE)
        self.assertTrue(c['faithful'])
        self.assertLess(c['exactness']['identical_fraction'], 0.5)

    def test_compressed_channel_is_not_faithful(self):
        ref = bursty()
        for s in (1.5, 2.0):
            c = check(ref, captured(compressed(ref, s), tail=4.0), RATE)
            self.assertFalse(c['faithful'])
            self.assertLess(c['window_correlation']['min'], WINDOW_MIN_CORRELATION)

    def test_small_time_scale_error_fails_the_windows(self):
        ref = bursty()
        c = check(ref, captured(compressed(ref, 1 + 1e-3)), RATE)   # 4 ms drift per 4 s: within the envelope grid
        self.assertLessEqual(abs(c['envelope_time_scale']['scale'] - 1), 0.005)
        self.assertFalse(c['faithful'])

    def test_truncated_tail(self):
        ref = bursty()
        ref[-72:] = 1000
        cap = captured(ref)
        lag = int(0.3 * RATE)
        cap[lag + len(ref) - 72:lag + len(ref)] = 0          # the last 72 samples never arrived
        e = check(ref, cap, RATE)['exactness']
        self.assertEqual((e['first_difference'], e['max_abs_difference']), (len(ref) - 72, 1000))
        self.assertAlmostEqual(e['identical_fraction'], 1 - 72 / len(ref))


class Windows(unittest.TestCase):
    def test_silent_windows_are_skipped(self):
        ref = np.zeros(RATE, np.int16)
        ref[:1600] = bursty(0.1, seed=6)[:1600] | 1
        w = window_correlations(ref, captured(ref), int(0.3 * RATE), RATE)
        self.assertEqual(len(w), 1)
        self.assertAlmostEqual(w[0], 1.0)

    def test_windows_past_the_capture_are_skipped(self):
        ref = bursty(1.0)
        self.assertEqual(len(window_correlations(ref, ref[:8000], 0, RATE)), 5)


class Levels(unittest.TestCase):
    def test_digital_zero_and_noise(self):
        x = np.zeros((1000, 2), np.int16)
        x[::2, 1] = np.array([-5, 5] * 250, np.int16)
        lv = levels(x)
        self.assertEqual(lv[0], {'channel': 0, 'rms_lsb': 0.0, 'peak_abs': 0, 'nonzero_fraction': 0.0})
        self.assertEqual((lv[1]['peak_abs'], lv[1]['nonzero_fraction']), (5, 0.5))
        self.assertAlmostEqual(lv[1]['rms_lsb'], np.sqrt(12.5))
        self.assertEqual(len(levels(np.ones(10, np.int16))), 1)


class Xruns(unittest.TestCase):
    def test_arecord_overrun_and_aplay_underrun(self):
        err = ("Recording WAVE 'c.wav' : Signed 16 bit Little Endian, Rate 16000 Hz, Stereo\n"
               "overrun!!! (at least 119.788 ms long)\nStatus:\n  state       : XRUN\n")
        self.assertEqual(xruns(err), ['overrun!!! (at least 119.788 ms long)'])
        self.assertEqual(xruns('underrun!!! (at least 3.1 ms long)\n'), ['underrun!!! (at least 3.1 ms long)'])
        self.assertEqual(xruns("Playing WAVE 'p.wav'\n  stop_threshold   : 8000\n"), [])


if __name__ == '__main__':
    unittest.main()
