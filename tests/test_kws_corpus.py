"""KWS Stage 2 corpus (issue #3): the kws01 list, TFDS's test-split read order,
WAV decoding, the TFDS train split, and the int8 calibration selection."""
import hashlib
import io
import sys
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

from kws_corpus import (SAMPLE_RATE, background_segment_starts, bins_agreement, decode_wav,
                        interleave_order, parse_y_labels, quantize_like_make_bin_files,
                        select_calibration, shard_boundaries, tfds_example, tfds_hash,
                        tfds_read_order, train_split)


def wav_bytes(samples, channels=1, rate=SAMPLE_RATE, width=2):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, '<i2').tobytes())
    return buf.getvalue()


class TestYLabels(unittest.TestCase):
    ROWS = 'tst_000000_Stop_7.bin,12,7\ntst_000001_Silence_10.bin, 12, 10\n\n'

    def test_parses_upstream_format(self):
        self.assertEqual(parse_y_labels(self.ROWS),
                         [('tst_000000_Stop_7.bin', 7), ('tst_000001_Silence_10.bin', 10)])

    def test_rejects_inconsistent_rows(self):
        for bad in ('tst_000001_Stop_7.bin,12,7',      # index gap
                    'tst_000000_Stop_7.bin,10,7',      # class count
                    'tst_000000_Stop_7.bin,12,6',      # label column vs name
                    'tst_000000_Left_7.bin,12,7',      # word vs label
                    'tst_000000_Stop_12.bin,12,12',    # out of range
                    'stop.bin,12,7'):
            with self.assertRaises(ValueError, msg=bad):
                parse_y_labels(bad)


class TestTfdsExample(unittest.TestCase):
    def test_keys_and_labels(self):
        self.assertEqual(tfds_example('./stop/563aa4e6_nohash_3.wav'), ('stop_563aa4e6_nohash_3.wav', 7))
        self.assertEqual(tfds_example('_silence_/a.wav'), ('_silence__a.wav', 10))
        self.assertEqual(tfds_example('_background_noise_/white_noise.wav')[1], 10)
        self.assertEqual(tfds_example('_unknown_/bed_x_nohash_0.wav')[1], 11)
        self.assertEqual(tfds_example('marvin/x_nohash_0.wav')[1], 11)

    def test_hash_is_salted_md5(self):
        self.assertEqual(tfds_hash('test', 'stop_a.wav'),
                         int(hashlib.md5(b'teststop_a.wav').hexdigest(), 16))
        self.assertNotEqual(tfds_hash('test', 'k'), tfds_hash('train', 'k'))


class TestReadOrder(unittest.TestCase):
    def test_shard_boundaries_round_half_to_even(self):
        # the Speech Commands test split: 4890 examples in 4 shards
        self.assertEqual(shard_boundaries(4890, 4), [1222, 2445, 3668, 4890])
        with self.assertRaises(ValueError):
            shard_boundaries(3, 4)

    def test_interleave_blocks_of_16(self):
        order = interleave_order(40, 2)
        self.assertEqual(order, list(range(0, 16)) + list(range(20, 36)) + list(range(16, 20))
                         + list(range(36, 40)))

    def test_interleave_refills_exhausted_slots(self):
        order = interleave_order(6, 3, cycle=2, block=1)   # shards [0,1] [2,3] [4,5]
        self.assertEqual(order, [0, 2, 1, 3, 4, 5])

    def test_read_order_is_a_permutation_starting_with_smallest_hashes(self):
        keys = [f'k{i}' for i in range(100)]
        order = tfds_read_order(keys)
        self.assertEqual(sorted(order), sorted(keys))
        self.assertEqual(order[:16], sorted(keys, key=lambda k: tfds_hash('test', k))[:16])


class TestWav(unittest.TestCase):
    def test_round_trip(self):
        s = np.array([0, 1, -1, 32767, -32768], np.int16)
        np.testing.assert_array_equal(decode_wav(wav_bytes(s)), s)

    def test_rejects_other_formats(self):
        for kw in ({'channels': 2}, {'rate': 8000}):
            with self.assertRaises(ValueError):
                decode_wav(wav_bytes(np.zeros(4, np.int16), **kw))


class TestTrainSplit(unittest.TestCase):
    def test_excludes_held_out_lists_and_running_tap(self):
        wavs = ['./yes/a.wav', './yes/b.wav', './no/c.wav', './_background_noise_/running_tap.wav',
                './_background_noise_/pink_noise.wav']
        self.assertEqual(train_split(wavs, ['yes/b.wav'], ['no/c.wav']),
                         ['_background_noise_/pink_noise.wav', 'yes/a.wav'])

    def test_background_segments_every_half_second(self):
        self.assertEqual(background_segment_starts(40000), [0, 8000, 16000])
        self.assertEqual(background_segment_starts(SAMPLE_RATE), [])


class TestCalibration(unittest.TestCase):
    CANDIDATES = {0: [f'a{i}' for i in range(30)], 1: [f'b{i}' for i in range(12)]}

    def test_deterministic_per_class_without_replacement(self):
        chosen = select_calibration(self.CANDIDATES, per_class=10, seed=2)
        self.assertEqual(chosen, select_calibration(dict(reversed(list(self.CANDIDATES.items()))),
                                                    per_class=10, seed=2))
        self.assertEqual(chosen, sorted(chosen))
        for label in (0, 1):
            ids = [k for l, k in chosen if l == label]
            self.assertEqual(len(set(ids)), 10)
        self.assertNotEqual(chosen, select_calibration(self.CANDIDATES, per_class=10, seed=3))

    def test_rejects_short_class(self):
        with self.assertRaises(ValueError):
            select_calibration({0: ['a', 'b']}, per_class=3)


class TestBins(unittest.TestCase):
    def test_make_bin_files_truncates_toward_zero(self):
        q = quantize_like_make_bin_files(np.array([1.7, -1.7, 0.0], np.float32), 1.0, 0)
        self.assertEqual(q.tolist(), [1, -1, 0])

    def test_agreement_counts(self):
        x = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 100.0]], np.float32)
        bins = quantize_like_make_bin_files(x, 1.0, 0).reshape(2, 3)
        bins[0, 0] += 1
        r = bins_agreement(x, bins, 1.0, 0)
        self.assertEqual((r['exact_elements'], r['within_1_lsb_elements'], r['max_abs_lsb']), (5, 6, 1))
        self.assertEqual((r['clips_all_exact'], r['clips_within_1_lsb']), (1, 2))
        self.assertEqual(r['max_abs_diff_in_range'], 1.0)


if __name__ == '__main__':
    unittest.main()
