"""KWS Stage 3 NumPy MFCC front end (issue #3): parameter handling and the
TensorFlow ops it reproduces (hann window, mel matrix, DCT, normalization)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from mfcc import (FFT_LENGTH, MEL_BINS, SAMPLE_RATE, SPECTROGRAM_BINS, MfccFrontEnd, dct_matrix,
                  frame_count, hann_window, hertz_to_mel, mel_weight_matrix, waveform)
from prepare_kws import COEFFS, FRAMES


class TestParameters(unittest.TestCase):
    def test_frames_match_the_model_input(self):
        self.assertEqual(frame_count(), FRAMES)
        self.assertEqual(frame_count(479), 0)
        self.assertEqual(frame_count(480), 1)

    def test_fft_length_is_next_power_of_two_of_the_window(self):
        self.assertEqual((FFT_LENGTH, SPECTROGRAM_BINS), (512, 257))


class TestHann(unittest.TestCase):
    def test_periodic(self):
        w = hann_window(8)
        np.testing.assert_allclose(w, [0, 0.1464466, 0.5, 0.8535534, 1, 0.8535534, 0.5, 0.1464466], atol=1e-7)


class TestMel(unittest.TestCase):
    def test_mel_scale_constants(self):
        self.assertAlmostEqual(float(hertz_to_mel(700.0)), 1127.0 * np.log(2.0))
        self.assertEqual(float(hertz_to_mel(0.0)), 0.0)

    def test_triangular_filters(self):
        m = mel_weight_matrix()
        self.assertEqual(m.shape, (SPECTROGRAM_BINS, MEL_BINS))
        self.assertTrue((m >= 0).all() and (m <= 1).all())
        self.assertTrue((m[0] == 0).all())                    # DC gets no weight
        hz = np.linspace(0, SAMPLE_RATE / 2, SPECTROGRAM_BINS)
        self.assertTrue((m[(hz <= 20.0) | (hz >= 4000.0)] == 0).all())
        peaks = m.argmax(0)
        self.assertTrue((np.diff(peaks) >= 0).all())           # filters ordered by frequency
        self.assertTrue((m.sum(0) > 0).all())                  # no empty filter

    def test_rejects_bad_band(self):
        for lo, hi in ((4000.0, 20.0), (-1.0, 100.0), (20.0, 9000.0)):
            with self.assertRaises(ValueError):
                mel_weight_matrix(lower_hz=lo, upper_hz=hi)


class TestDct(unittest.TestCase):
    def test_tf_unnormalized_dct2_scaled_by_rsqrt_2n(self):
        d = dct_matrix(MEL_BINS, MEL_BINS)
        gram = d.T @ d
        np.testing.assert_allclose(np.diag(gram), [2.0] + [1.0] * (MEL_BINS - 1), atol=1e-12)
        np.testing.assert_allclose(gram - np.diag(np.diag(gram)), 0, atol=1e-12)

    def test_constant_input_has_only_c0(self):
        y = np.full(MEL_BINS, 3.0) @ dct_matrix()
        self.assertAlmostEqual(y[0], 3.0 * np.sqrt(2.0 * MEL_BINS))
        np.testing.assert_allclose(y[1:], 0, atol=1e-12)

    def test_coefficient_count(self):
        self.assertEqual(dct_matrix().shape, (MEL_BINS, COEFFS))
        for bad in (0, MEL_BINS + 1):
            with self.assertRaises(ValueError):
                dct_matrix(MEL_BINS, bad)


class TestWaveform(unittest.TestCase):
    def test_divides_by_max_not_max_abs_and_pads(self):
        w = waveform(np.array([1, -4, 2], np.int16))
        self.assertEqual(w.shape, (SAMPLE_RATE,))
        np.testing.assert_array_equal(w[:3], [0.5, -2.0, 1.0])
        self.assertTrue((w[3:] == 0).all())

    def test_rejects_invalid_clips(self):
        for bad in (np.zeros(0, np.int16), np.zeros(SAMPLE_RATE + 1, np.int16),
                    np.zeros(10, np.int16), -np.ones(10, np.int16), np.zeros((2, 5), np.int16)):
            with self.assertRaises(ValueError):
                waveform(bad)


class TestFrontEnd(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.samples = rng.randint(-3000, 3000, SAMPLE_RATE).astype(np.int16)
        self.front = MfccFrontEnd()

    def test_output_is_contiguous_float32_nchw(self):
        x = self.front(self.samples)
        self.assertEqual((x.shape, x.dtype), ((1, 1, FRAMES, COEFFS), np.float32))
        self.assertTrue(x.flags['C_CONTIGUOUS'] and np.isfinite(x).all())

    def test_deterministic_and_gain_invariant(self):
        x = self.front(self.samples)
        np.testing.assert_array_equal(x, self.front(self.samples.copy()))
        np.testing.assert_array_equal(x, self.front(self.samples * 2))  # x / max(x) removes the gain exactly

    def test_padded_tail_is_the_log_offset_floor(self):
        x = self.front(self.samples[:SAMPLE_RATE // 2]).reshape(FRAMES, COEFFS)
        np.testing.assert_allclose(x[-1], np.log(1e-6) * dct_matrix().sum(0), atol=1e-5)


if __name__ == '__main__':
    unittest.main()
