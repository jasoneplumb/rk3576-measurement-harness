"""KWS Stage 4b live acquisition (issue #3): the capture record stream and its
C layout, the window schedule on the capture clock, the detector across gaps,
loss accounting against announced events, the capture-to-host clock fit, the
frame level, and the played-back reference alignment. Stage 6: the burst
reader, the sample capture instant, and burst invariance of the windows."""
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

from live_eval import (EPOCH_OFFSET_SAMPLES, FLAG_CLIPPED, FLAG_DISCONTINUITY, FLAG_NO_ANCHOR, FRAME, RECORD,
                       REC_EVENT, REC_FRAME, STAGES, epoch_offset,
                       WINDOWS, Pipeline, align_playback, alignment_accepted, burst_records, burst_summary,
                       by_frequency, capture_instant_ns, capture_loop, clock_fit, compare_playback, compare_windows,
                       detector_step, due_windows, exactness, level_dbfs, loss_accounting, map_segments,
                       over_hop_episodes, parse_record, recompute_windows, records, replay, split_records, xcorr_lag)
from stream_eval import HOP, WINDOW, Detector

PARAMS = {'smoothing_windows': 2, 'threshold': 0.8, 'refractory_samples': 32000}


def frame_bytes(index, flags=0, t_acq=1000, samples=None):
    s = np.zeros(FRAME, '<i2') if samples is None else np.asarray(samples, '<i2')
    return RECORD.pack(REC_FRAME, flags, index, index + FRAME, t_acq, t_acq - 50, t_acq + 70, 0, 2) + s.tobytes()


def event_bytes(kind, at, value, dropped=0):
    return RECORD.pack(REC_EVENT, kind, at, value, 0, 0, 0, 0, dropped)


def frames(*indices, disc=()):
    return [{'index': i, 'discontinuity': i in disc, 'anchored': True} for i in indices]


def probs(k, p):
    v = np.full(12, (1 - p) / 11)
    v[k] = p
    return v


class RecordLayout(unittest.TestCase):
    def test_python_layout_matches_the_c_struct(self):
        src = (ROOT / 'capture/ea_capture.c').read_text()
        body = re.search(r'typedef struct \{(.*?)\} rec;', src, re.S).group(1)
        types = re.findall(r'^\s*(uint32_t|uint64_t|int64_t)\s', body, re.M)
        code = ''.join({'uint32_t': 'I', 'uint64_t': 'Q', 'int64_t': 'q'}[t] for t in types)
        self.assertEqual('<' + code, RECORD.format)
        self.assertEqual(RECORD.size, 56)
        self.assertIn('sizeof(rec) == 56', src)
        for name, value in (('REC_FRAME', REC_FRAME), ('REC_EVENT', REC_EVENT),
                            ('FLAG_DISCONTINUITY', FLAG_DISCONTINUITY), ('FLAG_CLIPPED', FLAG_CLIPPED),
                            ('FLAG_NO_ANCHOR', FLAG_NO_ANCHOR), ('FRAME', FRAME)):
            self.assertRegex(src, rf'#define {name} {value}u\b')

    def test_frame_and_event_records(self):
        stream = io.BytesIO(frame_bytes(640, FLAG_DISCONTINUITY | FLAG_CLIPPED, samples=np.arange(FRAME))
                            + event_bytes(1, 320, 1, dropped=4) + event_bytes(2, 0, 77))
        out = list(records(stream))
        f, s = out[0]
        self.assertEqual((f['type'], f['index'], f['hw_pos'], f['t_acquire_ns'], f['t_hw_ns'], f['t_pop_ns']),
                         ('frame', 640, 960, 1000, 950, 1070))
        self.assertTrue(f['discontinuity'] and f['clipped'] and f['anchored'] and not f['silent'])
        np.testing.assert_array_equal(s, np.arange(FRAME))
        self.assertEqual(out[1][0], {'type': 'event', 'kind': 'QUEUE_OVERFLOW', 'at_sample': 320,
                                     'frames_dropped': 1, 'events_dropped': 4})
        self.assertIsNone(out[1][1])
        self.assertEqual(out[2][0]['gap_samples'], 77)
        self.assertFalse(parse_record(frame_bytes(0, FLAG_NO_ANCHOR)[:56])['anchored'])

    def test_torn_records_raise(self):
        with self.assertRaises(EOFError):
            list(records(io.BytesIO(frame_bytes(0)[:30])))
        with self.assertRaises(EOFError):
            list(records(io.BytesIO(frame_bytes(0)[:56])))
        with self.assertRaises(ValueError):
            parse_record(RECORD.pack(9, 0, 0, 0, 0, 0, 0, 0, 0))


class Schedule(unittest.TestCase):
    def test_contiguous_capture_reproduces_stage4_schedule(self):
        ends, prev = [], 0
        for end in range(FRAME, 40 * WINDOW + 1, FRAME):
            ends += due_windows(0, prev, end)
            prev = end
        self.assertEqual(ends, list(range(WINDOW, 40 * WINDOW + 1, HOP)))   # Stage 4's window_ends

    def test_one_window_per_hop_at_the_frame_that_completes_it(self):
        self.assertEqual(due_windows(0, WINDOW - FRAME, WINDOW), [WINDOW])
        self.assertEqual(due_windows(0, WINDOW, WINDOW + FRAME), [])
        self.assertEqual(due_windows(0, WINDOW + FRAME, WINDOW + HOP), [WINDOW + HOP])

    def test_no_window_straddles_a_gap(self):
        rng = np.random.RandomState(0)
        for _ in range(200):
            seg = int(rng.randint(0, 50 * HOP))
            before = seg + int(rng.randint(0, 3 * WINDOW))
            after = before + int(rng.randint(0, 3 * HOP))
            for e in due_windows(seg, before, after):
                self.assertEqual(e % HOP, 0)
                self.assertGreaterEqual(e - WINDOW, seg)
                self.assertTrue(before < e <= after)
        # a 320-sample gap at 100000: the next window ends on the grid, one full window later
        self.assertEqual(due_windows(100320, 100320, 120000)[0], 116480)

    def test_window_must_be_whole_hops(self):
        with self.assertRaises(ValueError):
            due_windows(0, 0, 10, window=1000, hop=640)


class DetectorAcrossGaps(unittest.TestCase):
    def test_history_is_cleared_after_a_gap(self):
        d = Detector(2, 0.8, 32000)
        detector_step(d, None, WINDOW, probs(3, 0.9))
        # consecutive window: the 2-window mean is complete and fires
        self.assertEqual(detector_step(d, WINDOW, WINDOW + HOP, probs(3, 0.9))[2], 'decision')
        d = Detector(2, 0.8, 32000)
        detector_step(d, None, WINDOW, probs(3, 0.9))
        # a window that does not follow directly starts a new history: still filling
        self.assertEqual(detector_step(d, WINDOW, WINDOW + 3 * HOP, probs(3, 0.9))[2], 'filling')

    def test_refractory_runs_on_the_capture_clock_across_gaps(self):
        d = Detector(1, 0.8, 32000)
        self.assertTrue(detector_step(d, None, WINDOW, probs(3, 0.9))[3])
        self.assertEqual(detector_step(d, WINDOW, WINDOW + 10 * HOP, probs(3, 0.9))[2], 'refractory')
        self.assertTrue(detector_step(d, WINDOW + 10 * HOP, WINDOW + 50 * HOP, probs(3, 0.9))[3])

    def test_replay_equals_the_online_steps(self):
        rng = np.random.RandomState(1)
        ends = [WINDOW + HOP * k for k in list(range(30)) + list(range(60, 90))]
        ps = [probs(int(rng.randint(10)), float(rng.uniform(0.3, 1.0))) for _ in ends]
        d, prev, online = Detector(2, 0.8, 32000), None, []
        for e, p in zip(ends, ps):
            online.append(detector_step(d, prev, e, p))
            prev = e
        self.assertEqual(replay(ends, ps, PARAMS), online)


class LossAccounting(unittest.TestCase):
    def test_clean_capture(self):
        r = loss_accounting(frames(0, 320, 640), [])
        self.assertTrue(r['clean'])
        self.assertEqual((r['lost_samples'], r['capture_clock_end'], r['samples_delivered']), (0, 960, 960))

    def test_queue_overflow_announced_after_the_flagged_frame(self):
        # frames 320..959 dropped (2 frames); the episode's event arrives later in the pipe
        ev = [{'kind': 'QUEUE_OVERFLOW', 'at_sample': 320, 'frames_dropped': 2}]
        r = loss_accounting(frames(0, 960, 1280, disc={960}), ev)
        self.assertEqual(r['gaps'], [{'at_sample': 320, 'samples': 640, 'announced': 640, 'flagged': True}])
        self.assertEqual((r['unexplained_loss_samples'], r['gaps_without_discontinuity_flag']), (0, 0))
        self.assertFalse(r['clean'])           # loss happened, even though every sample is accounted for

    def test_adapter_gap_of_any_size(self):
        ev = [{'kind': 'DISCONTINUITY', 'at_sample': 640, 'gap_samples': 1000}]
        r = loss_accounting(frames(0, 320, 1640, disc={1640}), ev)
        self.assertEqual((r['lost_samples'], r['unexplained_loss_samples']), (1000, 0))

    def test_unannounced_and_unflagged_loss(self):
        r = loss_accounting(frames(0, 960), [])
        self.assertEqual((r['unexplained_loss_samples'], r['gaps_without_discontinuity_flag']), (640, 1))
        r = loss_accounting(frames(0, 320, disc={320}), [])
        self.assertEqual(r['discontinuity_flag_without_gap'], 1)
        r = loss_accounting(frames(0, 320, 320), [])
        self.assertEqual(r['non_monotonic_frames'], 1)
        r = loss_accounting(frames(0, 320), [{'kind': 'QUEUE_OVERFLOW', 'at_sample': 640, 'frames_dropped': 1}])
        self.assertEqual(r['announced_after_last_frame_samples'], 320)
        self.assertFalse(r['clean'])

    def test_missing_anchor_or_fault_is_not_clean(self):
        f = frames(0, 320)
        f[1]['anchored'] = False
        self.assertEqual(loss_accounting(f, [])['unanchored_frames'], 1)
        self.assertFalse(loss_accounting(f, [])['clean'])
        self.assertFalse(loss_accounting(frames(0), [{'kind': 'ADAPTER_FAULT', 'at_sample': 320, 'code': 5}])['clean'])


class ClockFit(unittest.TestCase):
    def test_rate_and_ppm(self):
        idx = np.arange(1, 1001) * FRAME
        period = 1e9 / 16000 * (1 + 20e-6)                 # capture clock 20 ppm slow vs monotonic
        t = 5e12 + idx * period
        r = clock_fit(idx, t)
        self.assertAlmostEqual(r['ppm_vs_nominal'], -20.0, places=2)
        self.assertLess(r['residual_us']['max_abs'], 1e-3)
        jitter = np.random.RandomState(2).uniform(-100e3, 100e3, len(idx))
        self.assertLess(clock_fit(idx, t + jitter)['residual_us']['max_abs'], 120.0)
        self.assertIsNone(clock_fit([1], [1]))


class Level(unittest.TestCase):
    def test_dbfs(self):
        self.assertAlmostEqual(level_dbfs(np.full(FRAME, -32768)), 0.0, places=6)
        self.assertEqual(level_dbfs(np.zeros(FRAME)), -np.inf)
        self.assertAlmostEqual(level_dbfs(np.full(FRAME, round(32768 * 10 ** (-40 / 20)))), -40, delta=0.05)


class Frequency(unittest.TestCase):
    def test_grouping(self):
        w = [{'acq_to_decision_us': v, 'cpufreq_khz': {'policy4': k}}
             for v, k in ((4000, 2208000), (4100, 2208000), (14000, 408000))] + [{'acq_to_decision_us': 1}]
        g = by_frequency(w)
        self.assertEqual(list(g), ['408000', '2208000', 'None'])
        self.assertEqual((g['2208000']['n'], g['408000']['median_us']), (2, 14000))


class OverHopEpisodes(unittest.TestCase):
    def test_causes_and_catch_up(self):
        def w(i, lat_ms, inf_ms=1.3, total_ms=3.5):
            return {'window': i, 'end_sample': WINDOW + i * HOP, 't_acquire_ns': 0, 'acq_to_decision_us': lat_ms * 1e3,
                    'inference_us': inf_ms * 1e3, 'total_us': total_ms * 1e3}
        windows = [w(0, 4), w(1, 414, 411, 414), w(2, 379), w(3, 4), w(4, 45, total_ms=44), w(5, 4), w(6, 119),
                   w(7, 84), w(8, 4)]
        t_read = {x['end_sample']: 0 for x in windows}
        t_read[windows[6]['end_sample']] = 115_000_000
        e = over_hop_episodes(windows, t_read)
        self.assertEqual([(x['first_window'], x['cause'], x['windows']) for x in e],
                         [(1, 'inference_call', 2), (4, 'window_compute', 1), (6, 'evaluator_read', 2)])
        self.assertEqual(e[0]['max_acq_to_decision_us'], 414e3)


class PlaybackAlignment(unittest.TestCase):
    def test_integer_offset(self):
        rng = np.random.RandomState(3)
        ref = rng.randn(16000 * 8)
        cap = np.concatenate([0.01 * rng.randn(12345), 0.3 * ref, 0.01 * rng.randn(5000)])
        lag, score = xcorr_lag(ref[:16000], cap, 20000)
        self.assertEqual(lag, 12345)
        self.assertGreater(score, 0.99)
        a = align_playback(ref, cap, probe=16000, search=20000, tail_search=2000)
        self.assertEqual((a['offset_samples'], a['end_lag_samples']), (12345, 12345 + len(ref) - 16000))
        self.assertEqual(a['drift_ppm'], 0.0)

    def test_clock_ratio(self):
        rng = np.random.RandomState(4)
        ref = rng.randn(16000 * 30)
        ratio = 1 + 500e-6                                   # the player runs 500 ppm slow vs capture
        n = int(len(ref) * ratio)
        played = np.interp(np.arange(n) / ratio, np.arange(len(ref)), ref)
        cap = np.concatenate([np.zeros(4000), played, np.zeros(4000)]) + 0.01 * rng.randn(n + 8000)
        a = align_playback(ref, cap, probe=32000, search=8000, tail_search=1000)
        self.assertAlmostEqual(a['offset_samples'], 4000, delta=4)    # 500 ppm over the 2 s probe: 16 samples
        self.assertAlmostEqual(a['drift_ppm'], 500, delta=1e6 / (len(ref) - 32000) + 1)

    def test_map_segments(self):
        segs = [{'segment': 0, 'kind': 'silence', 'label': 10, 'label_name': 'silence', 'source': 'a',
                 'samples': 16000, 'stream_start': 0, 'stream_end': 16000},
                {'segment': 1, 'kind': 'positive', 'label': 3, 'label_name': 'no', 'source': 'b',
                 'samples': 16000, 'stream_start': 16000, 'stream_end': 32000}]
        out = map_segments(segs, 1000, 1.0, 40000)
        self.assertEqual([(s['kind'], s['stream_start'], s['stream_end']) for s in out],
                         [('room', 0, 1000), ('silence', 1000, 17000), ('positive', 17000, 33000),
                          ('room', 33000, 40000)])

    def test_registered_acceptance_rule(self):
        ok = {'start_score': 0.3, 'end_score': 0.9, 'drift_ppm': -1000.0}
        self.assertTrue(alignment_accepted(ok))
        for bad in ({'start_score': 0.299}, {'end_score': 0.104}, {'drift_ppm': 1000.5}):
            self.assertFalse(alignment_accepted({**ok, **bad}))

    def test_exactness(self):
        ref = np.arange(-50, 50, dtype=np.int16)
        cap = np.concatenate([np.zeros(7, np.int16), ref, np.zeros(3, np.int16)])
        self.assertEqual(exactness(ref, cap, 7), {'samples': 100, 'identical_fraction': 1.0,
                                                  'first_difference': None, 'max_abs_difference': 0})
        cap[7 + 98:7 + 100] = 0                              # a truncated tail
        e = exactness(ref, cap, 7)
        self.assertEqual((e['first_difference'], e['max_abs_difference']), (98, 49))
        self.assertIsNone(exactness(ref, cap, 20))           # the capture does not cover the reference


class PlaybackComparison(unittest.TestCase):
    @staticmethod
    def events(hits):
        """Positives 0..len-1 (hit: latency in samples, or None), one negative word."""
        out = [{'segment': k, 'kind': 'positive', 'decision_end': None if v is None else 1000 * k + v,
                'latency_samples': v} for k, v in enumerate(hits)]
        return out + [{'segment': 99, 'kind': 'negative', 'decision_end': None, 'latency_samples': None}]

    def test_paired_misses_false_activations_and_latency(self):
        s4 = self.events([8000, 8000, None, 9600, None])
        pb = self.events([8000, None, 12000, 10240, None])
        fa = [{'outcome': 'wrong_class'}, {'outcome': 'negative_word'}]
        room = {'outcome': 'filler', 'filler_kind': 'room'}
        c = compare_playback(pb, fa + [{'outcome': 'hit'}, room, {'outcome': 'filler', 'filler_kind': 'noise'}],
                             s4, [{'outcome': 'hit'}, {'outcome': 'duplicate'}])
        self.assertEqual((c['hits_stage4'], c['hits_playback']), (3, 3))
        self.assertEqual((c['hit_stage4_missed_playback'], c['hit_playback_missed_stage4']), ([1], [2]))
        self.assertEqual(c['misses_mcnemar_exact_p'], 1.0)
        self.assertEqual(c['false_activations'],
                         {'stage4': 1, 'playback_stream': 3, 'playback_room': 1, 'exact_conditional_p': 0.625})
        self.assertEqual(c['latency_playback_minus_stage4_s'],
                         {'events_hit_by_both': 2, 'identical': 1, 'median': 0.02, 'min': 0.0, 'max': 0.04})

    def test_refuses_unpaired_ledgers(self):
        with self.assertRaises(ValueError):
            compare_playback(self.events([1, 2]), [], self.events([1]), [])


# --- Stage 6 ----------------------------------------------------------------------

def stream_bytes(n_frames, seed=5):
    """n contiguous frames of pseudo-random audio, as ea_capture writes them."""
    rng = np.random.RandomState(seed)
    return b''.join(frame_bytes(k * FRAME, t_acq=10_000 + k, samples=rng.randint(-2000, 2000, FRAME))
                    for k in range(n_frames))


class FakeFront:
    def features(self, wav):
        w = np.asarray(wav, np.float64)
        return np.array([w.sum(), w.max(), w.min(), np.abs(w).mean()], np.float32)


class FakeBackend:
    """Deterministic logits from the features: a stand-in for the NPU, which
    Stage 4b showed returns bit-identical logits for identical input."""
    def infer(self, feats):
        f = np.asarray(feats, np.float64)
        return np.array([np.sin(f[0] * (k + 1)) * 4 for k in range(12)], np.float32)


class SplitRecords(unittest.TestCase):
    def test_complete_records_and_tail(self):
        buf = frame_bytes(0) + event_bytes(1, 320, 1) + frame_bytes(320)
        recs, rest = split_records(buf[:-10])                 # the second frame is cut short
        self.assertEqual([r['type'] for r, _ in recs], ['frame', 'event'])
        self.assertEqual(len(rest), len(frame_bytes(320)) - 10)
        recs, rest = split_records(rest + buf[-10:])
        self.assertEqual((recs[0][0]['index'], rest), (320, b''))
        self.assertEqual(split_records(b'')[0], [])


class BurstRecords(unittest.TestCase):
    def test_drains_on_the_monotonic_grid(self):
        """Fake clock, sleep, and read: deadlines at t0 + k * burst; a late
        drain is followed by an immediate one, and the grid does not shift."""
        t = {'now': 0}
        slept = []

        def clock():
            return t['now']

        def sleep(s):
            slept.append(round(s * 1e9))
            t['now'] += round(s * 1e9)
        a, b = frame_bytes(0), frame_bytes(320)
        script = [[a, BlockingIOError], [BlockingIOError], [b[:30], BlockingIOError], [b[30:], b'']]

        def read(fd, n):
            item = script[0].pop(0)
            if not script[0]:
                script.pop(0)
            if item is BlockingIOError:
                raise BlockingIOError
            if item == b[:30]:
                t['now'] += 250                              # this drain overruns the next deadline
            return item
        out = list(burst_records(0, 100, clock=clock, sleep=sleep, read=read))
        self.assertEqual([(r['index'], r['burst']) for r, _ in out], [(0, 1), (320, 4)])
        self.assertEqual(slept, [100, 100, 100])             # deadlines 100, 200, 300; the 4th is late
        self.assertEqual(out[1][0]['t_read_ns'], 550)

    def test_real_pipe_and_torn_tail(self):
        r, w = os.pipe()
        os.write(w, stream_bytes(3))
        os.close(w)
        os.set_blocking(r, False)
        got = [rec['index'] for rec, _ in burst_records(r, 1_000_000, sleep=lambda s: None)]
        os.close(r)
        self.assertEqual(got, [0, 320, 640])
        r, w = os.pipe()
        os.write(w, frame_bytes(0)[:100])
        os.close(w)
        os.set_blocking(r, False)
        with self.assertRaises(EOFError):
            list(burst_records(r, 1_000_000, sleep=lambda s: None))
        os.close(r)


class CaptureInstant(unittest.TestCase):
    def test_from_driver_position_and_timestamp(self):
        r = {'t_hw_ns': 1_000_000_000, 'hw_pos': 16000 + 3200}
        self.assertEqual(capture_instant_ns(r, 16000), 800_000_000)   # 3200 samples = 200 ms before t_hw
        self.assertIsNone(capture_instant_ns({'t_hw_ns': 5, 'hw_pos': 0}, 16000))   # WAV source
        self.assertIsNone(capture_instant_ns({'t_hw_ns': 0, 'hw_pos': 20000}, 16000))


class BurstInvariance(unittest.TestCase):
    """The decisive property of Stage 6's compute burst: the same record
    stream read continuously or in bursts yields the same windows, logits,
    states, and decisions; only evaluation instants move."""

    @staticmethod
    def run_loop(data, burst_ms):
        r, w = os.pipe()
        os.write(w, data)
        os.close(w)

        class Proc:
            stdout = os.fdopen(r, 'rb', buffering=0)
        with tempfile.TemporaryDirectory() as d:
            capture_loop(Proc, Path(d), Pipeline(FakeFront(), FakeBackend(), PARAMS), burst_ms=burst_ms)
            rows = [json.loads(x) for x in (Path(d) / WINDOWS).read_text().splitlines()]
        Proc.stdout.close()
        return rows

    def test_continuous_equals_burst(self):
        data = stream_bytes(80)                               # 1.6 s: windows end at 16000..25600
        cont, burst = self.run_loop(data, 0), self.run_loop(data, 1)
        keys = ('end_sample', 'peak', 'logits', 'score', 'class', 'state', 'decision')
        self.assertEqual(len(cont), 16)
        self.assertEqual([{k: x[k] for k in keys} for x in cont], [{k: x[k] for k in keys} for x in burst])
        self.assertTrue(all(x['burst'] is None for x in cont))
        self.assertTrue(all(x['burst'] >= 1 for x in burst))
        self.assertIsNotNone(cont[0]['sample_to_decision_us'])   # frame_bytes carries a driver pair

    def test_recompute_reproduces_the_online_windows(self):
        data = stream_bytes(80)
        online = self.run_loop(data, 1)
        recs, _ = split_records(data)
        frames_ = [r for r, _ in recs]
        pcm = np.concatenate([s for _, s in recs])
        offline = recompute_windows(frames_, pcm, Pipeline(FakeFront(), FakeBackend(), PARAMS))
        c = compare_windows(online, offline)
        self.assertTrue(c['schedule_identical'] and c['logits_bit_identical'] and c['states_identical']
                        and c['decisions_identical'])
        offline[3]['logits'][0] += 1e-6
        c = compare_windows(online, offline)
        self.assertFalse(c['logits_bit_identical'])
        self.assertEqual((c['windows_with_different_logits'], c['first_different_end_sample']),
                         (1, online[3]['end_sample']))


class BurstSummary(unittest.TestCase):
    def test_grouping(self):
        s = burst_summary([{'burst': b} for b in (1, 1, 1, 2, 3, 3)])
        self.assertEqual(s, {'bursts': 3, 'windows_per_burst': {'median': 2.0, 'min': 1, 'max': 3}})
        self.assertIsNone(burst_summary([{'burst': None}]))


class StageBounds(unittest.TestCase):
    """Stage 8 (#3): each window records the instants behind its stage durations,
    so a trace can place every stage exactly."""

    def test_bounds_are_the_instants_behind_the_durations(self):
        rows = BurstInvariance.run_loop(stream_bytes(80), 0)
        for r in rows:
            b = r['stage_bounds_ns']
            self.assertEqual(len(b), len(STAGES) + 1)
            self.assertTrue(all(isinstance(t, int) for t in b))
            self.assertEqual(b, sorted(b))
            for i, stage in enumerate(STAGES):
                self.assertEqual(r[f'{stage}_us'], (b[i + 1] - b[i]) / 1000, stage)
            self.assertEqual(r['total_us'], (b[-1] - b[0]) / 1000)
            self.assertGreaterEqual(r['t_decision_ns'], b[-1])     # decision stamped after the last stage

    def test_silent_window_skips_three_stages(self):
        data = b''.join(frame_bytes(k * FRAME, t_acq=10_000 + k) for k in range(80))   # all-zero audio
        rows = BurstInvariance.run_loop(data, 0)
        self.assertTrue(rows)
        for r in rows:
            b = r['stage_bounds_ns']
            self.assertEqual(r['peak'], 0)
            self.assertEqual(b[2], b[3])
            self.assertEqual(b[3], b[4])


class EpochOffset(unittest.TestCase):
    def test_midpoint_and_tightest_bracket(self):
        mono = iter([100, 130, 200, 210, 300, 360])         # brackets of 30, 10, 60 ns
        wall = iter([1_000_115, 1_000_204, 1_000_335])
        o = epoch_offset(3, wall=lambda: next(wall), mono=lambda: next(mono))
        self.assertEqual([x['uncertainty_ns'] for x in o['samples']], [15, 5, 30])
        self.assertEqual((o['offset_ns'], o['uncertainty_ns']), (1_000_204 - 205, 5))

    def test_real_clocks(self):
        o = epoch_offset()
        self.assertEqual(len(o['samples']), EPOCH_OFFSET_SAMPLES)
        self.assertGreater(o['offset_ns'], 0)
        self.assertLess(o['uncertainty_ns'], 1_000_000)


if __name__ == '__main__':
    unittest.main()
