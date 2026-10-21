#!/usr/bin/env python3
"""MFCC front end of the MLPerf Tiny KWS model in NumPy alone (issue #3,
Stage 3): the math of get_dataset.py's MFCC branch (is_training=False), as
kws_corpus.mfcc_fn runs it in TensorFlow, with no TensorFlow dependency, so
it runs on the board (numpy + rknn-toolkit-lite2 only).

Arithmetic is float64 throughout (numpy 1.26's pocketfft computes in float64
whatever the input), and the features are cast to the model's float32 input
at the end. TensorFlow computes the same ops in float32. The two are compared
under a contract whose tolerance is TensorFlow's own float32-vs-float64
deviation (scripts/pipeline_eval.py, docs/results-kws-stage3.md); this module
does not claim bit-equality with TensorFlow.

The parameters are kws_util.py's defaults and are the single source for
kws_corpus.py's TensorFlow pipeline too.
"""
import io
import wave

import numpy as np

from prepare_kws import COEFFS, FRAMES

SAMPLE_RATE = 16000
WINDOW_SAMPLES, STRIDE_SAMPLES = 480, 320     # 30 ms / 20 ms
FFT_LENGTH = 512                              # tf.signal.stft(fft_length=None): next power of 2
SPECTROGRAM_BINS = FFT_LENGTH // 2 + 1
MEL_BINS, LOWER_HZ, UPPER_HZ, LOG_OFFSET = 40, 20.0, 4000.0, 1e-6
SHIFT_PADDING, SHIFT_OFFSET = 2, 2            # get_dataset's fixed (non-training) time shift
MEL_BREAK_HZ, MEL_HIGH_Q = 700.0, 1127.0      # tf.signal mel scale constants


def decode_wav(data):
    """16 kHz mono 16-bit PCM WAV bytes -> int16 samples; refuses anything else."""
    with wave.open(io.BytesIO(data)) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f'expected mono 16-bit {SAMPLE_RATE} Hz, got {w.getparams()}')
        return np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.int16)


def hann_window(n):
    """tf.signal.hann_window(n, periodic=True)."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def hertz_to_mel(f):
    return MEL_HIGH_Q * np.log1p(np.asarray(f, np.float64) / MEL_BREAK_HZ)


def mel_weight_matrix(mel_bins=MEL_BINS, spectrogram_bins=SPECTROGRAM_BINS, sample_rate=SAMPLE_RATE,
                      lower_hz=LOWER_HZ, upper_hz=UPPER_HZ):
    """tf.signal.linear_to_mel_weight_matrix: triangular filters on the mel
    scale; the DC bin gets zero weight. [spectrogram_bins, mel_bins]."""
    if not 0 <= lower_hz < upper_hz <= sample_rate / 2:
        raise ValueError(f'need 0 <= lower < upper <= Nyquist, got {lower_hz}, {upper_hz}')
    linear_mel = hertz_to_mel(np.linspace(0.0, sample_rate / 2, spectrogram_bins)[1:])[:, None]
    edges = np.linspace(hertz_to_mel(lower_hz), hertz_to_mel(upper_hz), mel_bins + 2)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    weights = np.maximum(0.0, np.minimum((linear_mel - lower) / (center - lower),
                                         (upper - linear_mel) / (upper - center)))
    return np.pad(weights, [[1, 0], [0, 0]])


def dct_matrix(n=MEL_BINS, coeffs=COEFFS):
    """tf.signal.mfccs_from_log_mel_spectrograms: unnormalized DCT-II
    (2 sum x_n cos(pi k (2n + 1) / 2N)) scaled by 1/sqrt(2N); first `coeffs`
    columns. [n, coeffs]."""
    if not 0 < coeffs <= n:
        raise ValueError(f'need 0 < coeffs <= {n}, got {coeffs}')
    k, i = np.meshgrid(np.arange(coeffs), np.arange(n))
    return 2.0 * np.cos(np.pi * k * (2 * i + 1) / (2 * n)) / np.sqrt(2.0 * n)


def frame_count(samples=SAMPLE_RATE, window=WINDOW_SAMPLES, stride=STRIDE_SAMPLES):
    """tf.signal.frame without pad_end."""
    return 0 if samples < window else 1 + (samples - window) // stride


def waveform(samples):
    """int16 samples -> float64 waveform: x / max(x) (upstream uses max, not
    max |x|), zero-padded to one second. get_dataset's fixed 2-sample
    pad-and-slice is an identity on a one-second signal and is omitted."""
    s = np.asarray(samples)
    if s.ndim != 1 or not 0 < len(s) <= SAMPLE_RATE:
        raise ValueError(f'need 1..{SAMPLE_RATE} mono samples, got shape {s.shape}')
    peak = s.max()
    if peak <= 0:  # TensorFlow would divide by zero or flip the sign; neither is a valid clip
        raise ValueError(f'clip peak must be positive, got {peak}')
    wav = np.zeros(SAMPLE_RATE)
    wav[:len(s)] = s / float(peak)
    return wav


class MfccFrontEnd:
    """Constants (window, mel and DCT matrices) are built once, outside any
    timed region; features() is the per-clip work."""

    def __init__(self):
        if frame_count() != FRAMES:
            raise ValueError(f'parameters give {frame_count()} frames, model expects {FRAMES}')
        self.window = hann_window(WINDOW_SAMPLES)
        self.fft_length = FFT_LENGTH
        self.mel = mel_weight_matrix()
        self.dct = dct_matrix()

    def features(self, wav):
        """float64 one-second waveform -> contiguous float32 NCHW (1, 1, 49, 10)."""
        frames = np.lib.stride_tricks.sliding_window_view(wav, WINDOW_SAMPLES)[::STRIDE_SAMPLES]
        spectrogram = np.abs(np.fft.rfft(frames * self.window, n=self.fft_length))
        log_mel = np.log(spectrogram @ self.mel + LOG_OFFSET)
        return np.ascontiguousarray((log_mel @ self.dct).astype(np.float32).reshape(1, 1, FRAMES, COEFFS))

    def __call__(self, samples):
        return self.features(waveform(samples))
