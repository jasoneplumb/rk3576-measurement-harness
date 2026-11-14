"""Consolidated ROCK 4D baseline (issue #107): the committed configuration,
window selection and inference counting, the per-window record and its
validity checks, the repeatability floor, the board arm's loop, and the two
shell drivers.

No hardware: synthetic captures and arm records, a fake `ssh`, and an idle arm
of zero seconds run through the real board script.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import baseline_analyze as ba
import baseline_load as bl

NS = ba.NS
CONFIG = ROOT / ba.CONFIG
BOARD = ROOT / 'scripts' / 'baseline_board.sh'
DRIVER = ROOT / 'scripts' / 'baseline_session.sh'
T0 = 1_800_000_000 * NS          # board wall clock at the loop start
PERF0 = 5_000 * NS               # board monotonic clock at the loop start
OFFSET_S = 0.25                  # board - host


def config():
    return ba.load_config(CONFIG)


def small_config(tmp, settle=0, window=0, tail=0):
    """The committed configuration with a window short enough for a test."""
    cfg = config()
    cfg['window'].update({'settle_s': settle, 'window_s': window, 'tail_s': tail,
                          'gap_s': 0, 'arm_wait_timeout_s': 20})
    path = Path(tmp) / 'config.json'
    path.write_text(json.dumps(cfg))
    return path


def make_calls(n, period_ns=10_000_000, images=1000, top1=lambda i: i % 7):
    """n back-to-back calls, each `period_ns` long, stamped at their ends."""
    us = period_ns / 1000
    return [{'n': k, 'index': k % images, 'top1': top1(k % images),
             't_end_ns': PERF0 + (k + 1) * period_ns,
             'preprocess_us': 0.1 * us, 'inference_us': 0.8 * us,
             'postprocess_us': 0.1 * us, 'total_us': us} for k in range(n)]


def make_arm(cfg, arm_name, seconds, config_sha, **over):
    spec = cfg['arms'][arm_name]
    span = {'start': {'wall_ns': T0, 'perf_ns': PERF0},
            'end': {'wall_ns': T0 + int(seconds * NS), 'perf_ns': PERF0 + int(seconds * NS)}}
    arm = {'complete': True, 'span': span, 'git_commit': 'c' * 40, 'git_dirty': False,
           'config_sha256': config_sha, 'boot_id': 'boot-1', 'foreign_pre': [], 'foreign_post': [],
           'pre': {'thermal_mc': {'thermal_zone0': 45000}}, 'post': {'thermal_mc': {'thermal_zone0': 47000}}}
    if spec['kind'] == 'load':
        arm.update({'model_sha256': spec['model_sha256'],
                    'inputs_sha256': cfg['corpus']['inputs_sha256'],
                    'runtime_library': {'path': cfg['runtime']['librknnrt_path'],
                                        'sha256': cfg['runtime']['librknnrt_sha256']}})
    arm.update(over)
    return arm


def make_packets(seconds, watts, hz=25):
    """A constant-power capture covering the arm, in host time."""
    host0 = T0 - int(OFFSET_S * NS)
    step = NS // hz
    return [{'ns': host0 - NS + k * step, 'w': watts, 'vs': [5.1]}
            for k in range(int((seconds + 2) * hz))]


OFFSETS = [{'offset_s': OFFSET_S, 'uncertainty_s': 0.1}, {'offset_s': OFFSET_S, 'uncertainty_s': 0.1}]
META = {'start': {}, 'stop': {}}


class ConfigTest(unittest.TestCase):
    def test_committed_config_is_consistent(self):
        cfg = config()
        schedule = ba.check_schedule(cfg)
        self.assertEqual(len(schedule), 2 * len(cfg['arms']))
        first = [a for p, a in schedule if p == '1']
        second = [a for p, a in schedule if p == '2']
        self.assertEqual(second, first[::-1], 'pass 2 mirrors pass 1')
        for digest in bl.pinned_artifacts(cfg).values():
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
        self.assertEqual(ba.arm_seconds(cfg), 340)

    def test_project_measurement_defaults(self):
        g = config()['golden']
        self.assertEqual((g['warmup'], g['iterations'], g['repeats'], len(g['invocations'])),
                         (30, 200, 3, 2))

    def test_derived_keys(self):
        cfg = config()
        self.assertEqual(ba.cfg_get(cfg, 'load_arms'), 'fp16 i8')
        self.assertEqual(ba.cfg_get(cfg, 'golden_suffixes'), '- _repeat')
        self.assertEqual(ba.cfg_get(cfg, 'window.window_s'), 300)

    def test_schedule_rejects_bad_specs(self):
        for bad in (['1:idle', '1:nope'], ['1:idle', '1:idle'], ['1:idle', '1:fp16'], ['idle']):
            cfg = config()
            cfg['schedule'] = bad
            with self.assertRaises(ValueError):
                ba.check_schedule(cfg)


class StatisticsTest(unittest.TestCase):
    def test_percentile_matches_numpy(self):
        values = sorted(float(v) for v in np.random.default_rng(7).gamma(2.0, 3.0, 997))
        for q in (0, 50, 90, 95, 99, 100):
            self.assertAlmostEqual(ba.percentile(values, q), float(np.percentile(values, q)), places=9)

    def test_summary_keys(self):
        s = ba.summarize_us([3.0, 1.0, 2.0])
        self.assertEqual((s['n'], s['median_us'], s['min_us'], s['max_us'], s['mean_us']),
                         (3, 2.0, 1.0, 3.0, 2.0))


class WindowSelectionTest(unittest.TestCase):
    SPAN = {'start': {'wall_ns': T0, 'perf_ns': PERF0},
            'end': {'wall_ns': T0 + 40 * NS, 'perf_ns': PERF0 + 40 * NS}}

    def test_load_window_counts_exactly(self):
        calls = make_calls(4000)                       # 10 ms each: 40 s
        t0, t1, inside = ba.load_window(self.SPAN, calls, settle_s=5, window_s=30)
        self.assertEqual(t0, PERF0 + 5 * NS)           # the stamp ending call 499
        self.assertEqual(t1, PERF0 + 35 * NS)
        self.assertEqual(len(inside), 3000)
        self.assertEqual((inside[0]['n'], inside[-1]['n']), (500, 3499))

    def test_window_is_bounded_by_stamps_not_by_the_nominal_length(self):
        calls = make_calls(1300, period_ns=30_000_000)  # 30 ms each
        t0, t1, inside = ba.load_window(self.SPAN, calls, settle_s=5, window_s=30)
        # first stamp >= 5 s is 5.01 s; the last stamp <= 35.01 s is 35.01 s
        self.assertEqual(t0, PERF0 + 5_010_000_000)
        self.assertEqual(t1 - t0, len(inside) * 30_000_000)
        self.assertLessEqual(t1 - t0, 30 * NS)

    def test_short_arm_selects_nothing(self):
        self.assertIsNone(ba.load_window(self.SPAN, make_calls(100), settle_s=5, window_s=30))
        self.assertIsNone(ba.load_window(self.SPAN, [], settle_s=5, window_s=30))

    def test_idle_window(self):
        self.assertEqual(ba.idle_window(self.SPAN, 5, 30), (PERF0 + 5 * NS, PERF0 + 35 * NS))
        self.assertIsNone(ba.idle_window(self.SPAN, 5, 36))

    def test_anchor_disagreement(self):
        span = json.loads(json.dumps(self.SPAN))
        self.assertEqual(ba.anchor_disagreement_s(span), 0.0)
        span['end']['wall_ns'] += 20_000_000            # a 20 ms wall-clock step
        self.assertAlmostEqual(ba.anchor_disagreement_s(span), 0.02)

    def test_first_top1_and_stability(self):
        calls = [{'index': 0, 'top1': 5}, {'index': 1, 'top1': 9}, {'index': 0, 'top1': 5},
                 {'index': 1, 'top1': 8}]
        first, stable = ba.first_top1(calls, 3)
        self.assertEqual(first, [5, 9, None])
        self.assertEqual(stable, [True, False, True])


class WindowRecordTest(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.cfg['window'].update({'settle_s': 5, 'window_s': 30, 'tail_s': 5})
        self.sha = 'f' * 64

    def record(self, arm_name='fp16', watts=5.0, calls=None, offsets=OFFSETS, meta=META, **over):
        arm = make_arm(self.cfg, arm_name, 40, self.sha, **over)
        if calls is None:
            calls = make_calls(4000) if arm_name != 'idle' else []
        return ba.window(self.cfg, '1', arm_name, arm, calls, offsets, make_packets(40, watts), meta, self.sha)

    def test_valid_load_window(self):
        w = self.record()
        self.assertTrue(w['integrity']['valid'], w['integrity'])
        self.assertEqual(w['inferences'], 3000)
        self.assertAlmostEqual(w['window_s'], 30.0)
        self.assertAlmostEqual(w['mean_power_w'], 5.0, places=6)
        self.assertAlmostEqual(w['throughput_ips'], 100.0)
        self.assertAlmostEqual(w['energy_per_inference_j'], 5.0 * 30 / 3000, places=9)
        self.assertAlmostEqual(w['latency']['inference_us']['median_us'], 8000.0)
        # 2 * u_offset / T, with full coverage and no CRC-bad packets
        self.assertAlmostEqual(w['rel_uncertainty'], 2 * 0.1 / 30, places=4)

    def test_valid_idle_window(self):
        w = self.record('idle', watts=3.0)
        self.assertTrue(w['integrity']['valid'], w['integrity'])
        self.assertNotIn('inferences', w)
        self.assertAlmostEqual(w['energy_j'], 90.0, places=4)

    def test_each_violation_invalidates(self):
        cases = {
            'git_clean': {'git_dirty': True},
            'config_matches': {'config_sha256': 'e' * 64},
            'no_foreign_processes': {'foreign_post': ['123 cg-run thing']},
            'artifacts_match': {'model_sha256': 'a' * 64},
            'arm_complete': {'complete': False},
        }
        for check, over in cases.items():
            w = self.record(**over)
            self.assertFalse(w['integrity'][check], check)
            self.assertFalse(w['integrity']['valid'], check)

    def test_wrong_runtime_library_invalidates(self):
        w = self.record(runtime_library={'path': '/lib/x', 'sha256': 'b' * 64})
        self.assertFalse(w['integrity']['artifacts_match'])

    def test_clock_step_invalidates(self):
        arm = make_arm(self.cfg, 'fp16', 40, self.sha)
        arm['span']['end']['wall_ns'] += 50_000_000
        w = ba.window(self.cfg, '1', 'fp16', arm, make_calls(4000), OFFSETS, make_packets(40, 5.0),
                      META, self.sha)
        self.assertFalse(w['integrity']['clock_anchor_ok'])

    def test_one_offset_probe_is_not_enough(self):
        self.assertFalse(self.record(offsets=OFFSETS[:1])['integrity']['offset_both_probes_ok'])

    def test_missing_stop_record_invalidates(self):
        self.assertFalse(self.record(meta={'start': {}})['integrity']['stop_record_present'])

    def test_missing_arm_is_invalid_not_a_crash(self):
        w = ba.window(self.cfg, '1', 'fp16', None, [], [], [], {}, self.sha)
        self.assertFalse(w['integrity']['valid'])
        self.assertIsNone(w['mean_power_w'])
        self.assertEqual(w['inferences'], 0)

    def test_capture_gap_fails_coverage(self):
        arm = make_arm(self.cfg, 'fp16', 40, self.sha)
        packets = [p for p in make_packets(40, 5.0)
                   if not (T0 + 10 * NS <= p['ns'] <= T0 + 20 * NS)]
        w = ba.window(self.cfg, '1', 'fp16', arm, make_calls(4000), OFFSETS, packets, META, self.sha)
        self.assertFalse(w['integrity']['coverage_ok'])


class FloorTest(unittest.TestCase):
    @staticmethod
    def w(arm, p, power, u=0.002, valid=True, n=3000):
        return {'arm': arm, 'pass': p, 'tag': ba.tag(p, arm), 'mean_power_w': power, 'u_w': u,
                'window_s': 30.0, 'inferences': n, 'integrity': {'valid': valid}}

    def test_repeat_floor_is_the_largest_same_arm_difference(self):
        ws = [self.w('idle', '1', 3.00), self.w('idle', '2', 3.02),
              self.w('fp16', '1', 4.00), self.w('fp16', '2', 4.05),
              self.w('i8', '1', 3.80), self.w('i8', '2', 9.99, valid=False)]
        u, diffs = ba.repeat_floor(ws)
        self.assertAlmostEqual(u, 0.05)
        self.assertEqual(sorted(diffs), ['fp16', 'idle'])

    def test_no_repeat_means_no_floor(self):
        self.assertEqual(ba.repeat_floor([self.w('idle', '1', 3.0)]), (None, {}))

    def test_increment_uses_the_floor_not_the_budget(self):
        load, idle = self.w('fp16', '1', 3.03), self.w('idle', '1', 3.00)
        by_budget = ba.increment(load, idle, u_repeat=0.001)
        self.assertTrue(by_budget['resolved'])            # 30 mW against a 4 mW budget
        by_floor = ba.increment(load, idle, u_repeat=0.05)
        self.assertFalse(by_floor['resolved'])            # 30 mW against a 50 mW floor
        self.assertAlmostEqual(by_floor['floor_w'], 0.05)
        self.assertAlmostEqual(by_floor['energy_per_inference_above_idle_j'], 0.03 * 30 / 3000)
        self.assertAlmostEqual(by_floor['u_energy_per_inference_above_idle_j'], 0.05 * 30 / 3000)

    def test_load_below_idle_is_never_resolved(self):
        load, idle = self.w('fp16', '1', 2.0), self.w('idle', '1', 3.0)
        inc = ba.increment(load, idle, u_repeat=0.01)
        self.assertAlmostEqual(inc['delta_w'], -1.0)
        self.assertFalse(inc['resolved'])                 # 1 W the wrong way is not "exceeds"

    def test_undecidable_increment_is_unresolved(self):
        load, idle = self.w('fp16', '1', 4.0), self.w('idle', '1', 3.0)
        self.assertFalse(ba.increment(load, idle, None)['resolved'])
        self.assertFalse(ba.increment(load, None, 0.01)['resolved'])
        self.assertFalse(ba.increment(load, self.w('idle', '1', 3.0, valid=False), 0.01)['resolved'])


class VendorLogTest(unittest.TestCase):
    def test_parses_average_and_versions(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'vendor_fp16.log').write_text(
                'rknn_api/rknnrt version: 2.3.2 (429f97ae6b@2025-04-09T09:09:27), driver version: 0.9.8\n'
                '   0: Elapse Time = 5.43ms, FPS = 184.06\nAvg Time 4.62ms, Avg FPS = 216.513\n')
            v = ba.vendor_block(cfg, d)
        self.assertEqual((v['fp16']['avg_ms'], v['fp16']['rknnrt_version'], v['fp16']['driver_version']),
                         (4.62, '2.3.2', '0.9.8'))
        self.assertFalse(v['i8']['present'])


class LoadLoopTest(unittest.TestCase):
    def test_loop_walks_the_corpus_and_stops_at_the_deadline(self):
        now = [0]

        def clock():
            now[0] += 250_000_000                       # every stamp is 0.25 s later
            return now[0]

        def timed(backend, x):
            return {'total_us': 1.0}, None, None, int(x[0])

        real = bl.anchor
        bl.anchor = lambda: {'wall_ns': 99, 'perf_ns': 0}
        try:
            start, rows = bl.run_loop(None, np.arange(3), 1.0, timed, clock)
        finally:
            bl.anchor = real
        self.assertEqual(start['perf_ns'], 0)
        self.assertEqual([r[1] for r in rows], [0, 1, 2, 0])     # cyclic image index
        self.assertEqual([r[2] for r in rows], [0, 1, 2, 0])     # the top-1 it was handed
        self.assertEqual(rows[-1][3], 1_000_000_000)             # first stamp >= the deadline

    def test_stale_artifacts(self):
        digests = {'a': 'x', 'b': 'y'}

        def digest(path):
            if path == 'gone':
                raise OSError('missing')
            return digests[path]

        self.assertEqual(bl.stale_artifacts({'a': 'x'}, digest), {})
        self.assertEqual(bl.stale_artifacts({'a': 'x', 'b': 'z', 'gone': 'q'}, digest),
                         {'b': {'configured': 'z', 'now': 'y'},
                          'gone': {'configured': 'q', 'now': 'missing'}})

    def test_library_version_string(self):
        with tempfile.TemporaryDirectory() as d:
            lib = Path(d, 'lib.so')
            lib.write_bytes(b'\x7fELF\x00junk\x00librknnrt version: 2.3.2 (429f97ae6b@2025)\x00more')
            self.assertEqual(bl.library_version(lib), '2.3.2 (429f97ae6b@2025)')
            self.assertIsNone(bl.library_version(Path(d, 'absent')))


def write_evidence(tmp, dirty=(), skip_vendor=False, idle_w=(3.00, 3.01), predictions=None):
    """A synthetic two-pass session: evidence tree, capture and configuration.

    fp16 runs at 5.0 W and 10 ms a call, int8 at 4.5 W and 8 ms; idle at
    `idle_w` per pass. Labels are index % 10; the host fp32 reference and fp16
    are right on the first 531 images and wrong identically after; int8 is
    right on the first 525. Tags in `dirty`
    get a dirty tree, which invalidates their window."""
    tmp = Path(tmp)
    cfg = config()
    cfg['window'].update({'settle_s': 5, 'window_s': 30, 'tail_s': 5})
    if predictions:
        cfg['predictions'].update(predictions)
    labels = [i % 10 for i in range(1000)]
    (tmp / 'labels.csv').write_text('class\n' + ''.join(f'{c}\n' for c in labels))
    logits = np.zeros((1000, 10), np.float32)
    for i, c in enumerate(labels):
        logits[i, c if i < 531 else (c + 1) % 10] = 1.0
    np.save(tmp / 'host_logits.npy', logits)
    cfg['corpus'].update({'labels_csv': str(tmp / 'labels.csv'), 'host_logits': str(tmp / 'host_logits.npy')})
    cpath = tmp / 'config.json'
    cpath.write_text(json.dumps(cfg))
    sha = ba.sha256_file(cpath)
    right = {'fp16': 531, 'i8': 525}
    wrong = {'fp16': 1, 'i8': 2}          # fp16 errs exactly as the host does; int8 differently
    power = {'fp16': 5.0, 'i8': 4.5}
    period = {'fp16': 10_000_000, 'i8': 8_000_000}
    evid, board = tmp / 'evid', tmp / 'evid' / 'board'
    lines = [json.dumps({'type': 'meta', 'event': 'start', 'host_ns': 0})]
    for k, (p, arm_name) in enumerate(ba.check_schedule(cfg)):
        shift = k * 50 * NS
        t = ba.tag(p, arm_name)
        arm = make_arm(cfg, arm_name, 40, sha, git_dirty=t in dirty)
        for edge in ('start', 'end'):
            arm['span'][edge] = {key: v + shift for key, v in arm['span'][edge].items()}
        (board / t).mkdir(parents=True)
        (board / t / 'arm.json').write_text(json.dumps(arm))
        watts = idle_w[int(p) - 1] if arm_name == 'idle' else power[arm_name]
        if arm_name != 'idle':
            calls = make_calls(40 * NS // period[arm_name], period[arm_name],
                               top1=lambda i, a=arm_name: (i % 10 if i < right[a]
                                                              else (i + wrong[a]) % 10))
            for c in calls:
                c['t_end_ns'] += shift
            (board / t / 'calls.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in calls))
        (evid / f'{t}_offsets.json').write_text(json.dumps(OFFSETS))
        for pkt in make_packets(48, watts):
            lines.append(json.dumps({'type': 'sample', 'packet_ns': pkt['ns'] + shift, 'idx': 0,
                                     'v': 5.0, 'a': watts / 5.0, 'w': watts, 'crc_ok': True}))
    lines.append(json.dumps({'type': 'meta', 'event': 'stop', 'host_ns': 1}))
    (evid / 'capture.jsonl').write_text('\n'.join(lines) + '\n')
    stage = {'median_us': 1.0, 'p90_us': 2.0, 'p99_us': 3.0}
    for arm_name in ('fp16', 'i8'):
        for suffix in cfg['golden']['invocations']:
            d = board / f'golden_{arm_name}{suffix}'
            d.mkdir()
            (d / 'rknn_summary.json').write_text(json.dumps({
                'all_correct': arm_name == 'fp16', 'model_sha256': cfg['arms'][arm_name]['model_sha256'],
                'git_commit': 'c' * 40, 'git_dirty': False, 'warmup': 30, 'iterations': 200, 'repeats': 3,
                'atol': 0.1, 'rtol': 0.0, 'run_inference_median_us': [1.0, 1.0, 1.0],
                'run_reports': [{'stages': {'inference_us': stage}}] * 3,
                'memory_footprint': {'peak_rss_kib': 95000}}))
        if not skip_vendor:
            (board / f'vendor_{arm_name}.log').write_text(
                'rknn_api/rknnrt version: 2.3.2 (abc@2025), driver version: 0.9.8\n'
                'Avg Time 4.00ms, Avg FPS = 250.000\n')
    (board / 'versions.json').write_text(json.dumps({'kernel_release': 'test'}))
    return cpath, evid


def run_report(tmp, **kw):
    import argparse
    import contextlib
    import io
    cpath, evid = write_evidence(tmp, **kw)
    out = Path(tmp) / 'summary.json'
    with contextlib.redirect_stdout(io.StringIO()):
        ba.report(argparse.Namespace(config=str(cpath), evid=str(evid),
                                     log=str(evid / 'capture.jsonl'), out=str(out)))
    return json.loads(out.read_text())


class ReportTest(unittest.TestCase):
    """The layer that turns window records into the registered verdicts."""

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            cls.clean = run_report(d)

    def results(self, summary):
        return {k: v['result'] for k, v in summary['predictions'].items() if k != 'all_pass'}

    def test_clean_session_round_trip(self):
        s = self.clean
        self.assertTrue(s['baseline_complete'])
        self.assertEqual(s['session']['all_windows_valid'], True)
        self.assertEqual(set(self.results(s).values()), {'PASS'})
        self.assertTrue(s['predictions']['all_pass'])
        fp16, i8 = s['arms']['fp16'], s['arms']['i8']
        self.assertAlmostEqual(fp16['throughput_ips'], 100.0, places=6)
        self.assertAlmostEqual(i8['throughput_ips'], 125.0, places=6)
        self.assertAlmostEqual(fp16['energy_per_inference_j'], 5.0 / 100.0, places=6)
        self.assertAlmostEqual(i8['energy_per_inference_j'], 4.5 / 125.0, places=6)
        # above idle: each pass against its own idle window, then the mean
        self.assertAlmostEqual(fp16['energy_per_inference_above_idle_j'], (5.0 - 3.005) / 100.0, places=6)
        self.assertAlmostEqual(s['power_repeatability']['u_repeat_w'], 0.01, places=6)
        self.assertEqual(fp16['inferences'], 6000)
        self.assertAlmostEqual(fp16['inference_latency_pooled']['median_us'], 8000.0)
        self.assertNotIn('_inference_us', s['windows'][1])

    def test_accuracy_and_pairing(self):
        acc = self.clean['accuracy']
        self.assertEqual((acc['host_fp32']['top1']['k'], acc['fp16']['top1']['k'], acc['i8']['top1']['k']),
                         (531, 531, 525))
        self.assertEqual(acc['fp16']['vs_host_fp32']['top1_agreement']['k'], 1000)
        self.assertEqual(acc['fp16']['images_stable_across_calls'], 1000)
        self.assertEqual((acc['fp16_vs_i8']['fp16_only_correct'], acc['fp16_vs_i8']['i8_only_correct']), (6, 0))

    def test_golden_and_vendor_blocks(self):
        s = self.clean
        self.assertEqual(sorted(s['golden']), ['golden_fp16', 'golden_fp16_repeat', 'golden_i8', 'golden_i8_repeat'])
        self.assertTrue(s['golden']['golden_fp16']['all_correct'])
        self.assertFalse(s['golden']['golden_i8']['all_correct'])
        self.assertEqual(s['golden']['golden_fp16']['run_inference_p99_us'], [3.0, 3.0, 3.0])
        self.assertEqual(s['vendor_control']['i8']['avg_ms'], 4.0)

    def test_analysis_provenance(self):
        an = self.clean['analyzer']
        for key in ('utc', 'script_sha256', 'energy_rules_sha256', 'git_commit', 'git_dirty',
                    'container_image', 'container_image_id', 'python', 'numpy_version',
                    'resolved_packages'):
            self.assertIn(key, an)
        self.assertEqual(an['numpy_version'], np.__version__)

    def test_coverage_map_marks_the_unmeasured(self):
        cov = self.clean['coverage']
        for key in ('npu_execution_time', 'inference_only_energy_boundary_1', 'per_rail_energy_boundary_2'):
            self.assertTrue(cov[key].startswith('NOT measured'), key)

    def test_invalid_load_window_cannot_pass_a_prediction(self):
        with tempfile.TemporaryDirectory() as d:
            s = run_report(d, dirty=('p2_i8',))
        self.assertFalse(s['baseline_complete'])
        r = self.results(s)
        for key in ('P2_load_resolved', 'P5_int8_faster', 'P6_int8_cheaper'):
            self.assertEqual(r[key], 'FAIL', key)
        # fp16 and idle are untouched, so the predictions about them still hold
        for key in ('P1_idle_in_band', 'P3_fp16_matches_host', 'P4_fp16_accuracy_tracks_host'):
            self.assertEqual(r[key], 'PASS', key)
        i8 = s['arms']['i8']
        self.assertEqual((i8['valid_windows'], i8['all_windows_valid']), (1, False))
        self.assertEqual(sorted(i8['throughput_ips_by_pass']), ['1'])

    def test_invalid_idle_window_fails_everything_that_needs_idle(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.results(run_report(d, dirty=('p1_idle',)))
        for key in ('P1_idle_in_band', 'P2_load_resolved', 'P5_int8_faster', 'P6_int8_cheaper'):
            self.assertEqual(r[key], 'FAIL', key)

    def test_invalid_fp16_window_fails_the_accuracy_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.results(run_report(d, dirty=('p1_fp16',)))
        self.assertEqual((r['P3_fp16_matches_host'], r['P4_fp16_accuracy_tracks_host']), ('FAIL', 'FAIL'))

    def test_p1_band_edges(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.results(run_report(d, predictions={'p1_idle_power_w': [3.1, 4.0]}))
        self.assertEqual(r['P1_idle_in_band'], 'FAIL')

    def test_p2_fails_when_the_floor_exceeds_the_increment(self):
        # idle passes 2 W apart: u_repeat (2 W) exceeds both load increments
        with tempfile.TemporaryDirectory() as d:
            s = run_report(d, idle_w=(2.0, 4.0))
        self.assertEqual(self.results(s)['P2_load_resolved'], 'FAIL')
        self.assertAlmostEqual(s['power_repeatability']['u_repeat_w'], 2.0, places=6)

    def test_p3_and_p4_thresholds(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.results(run_report(d, predictions={'p3_min_fp16_host_agreement': 1.0,
                                                        'p4_max_accuracy_delta': 0.0}))
        # fp16 equals the host on every image here, so both hold at the limit
        self.assertEqual((r['P3_fp16_matches_host'], r['P4_fp16_accuracy_tracks_host']), ('PASS', 'PASS'))

    def test_missing_vendor_evidence_is_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            s = run_report(d, skip_vendor=True)
        self.assertFalse(s['baseline_complete'])
        self.assertFalse(s['vendor_control']['fp16']['present'])


FAKE_SSH = """#!/bin/sh
# Stands in for the board: answers the clock probe, logs every other command.
for a in "$@"; do last=$a; done
case "$last" in
  "date +%s%N") echo "$(date +%s)000000000"; exit 0 ;;
esac
echo "$last" >> "$FAKE_SSH_LOG"
case "$last" in
  *"arm-wait $FAIL_WAIT"*) exit 1 ;;
esac
exit 0
"""


class DriverTest(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        b = self.tmp / 'bin'
        b.mkdir()
        (b / 'ssh').write_text(FAKE_SSH)
        (b / 'ssh').chmod(0o755)
        self.log = self.tmp / 'ssh.log'
        self.evid = self.tmp / 'evid'
        self.env = {**os.environ, 'PATH': f'{b}:{os.environ["PATH"]}',
                    'BASELINE_CONFIG': str(small_config(self.tmp)), 'EVID': str(self.evid),
                    'FAKE_SSH_LOG': str(self.log), 'LAUNCH_S': '0', 'FAIL_WAIT': 'none'}

    def tearDown(self):
        self._d.cleanup()

    def run_driver(self, *args, **env):
        return subprocess.run(['sh', str(DRIVER), *args], cwd=ROOT, env={**self.env, **env},
                              capture_output=True, text=True, timeout=120)

    def board_commands(self):
        return [l.split('baseline_board.sh ', 1)[1] for l in self.log.read_text().splitlines()
                if 'baseline_board.sh ' in l]

    def test_windows_follow_the_schedule_with_bracketing_probes(self):
        r = self.run_driver('windows')
        self.assertEqual(r.returncode, 0, r.stderr)
        expected = ['preflight', 'boot']
        for spec in config()['schedule']:
            p, arm = ba.parse_spec(spec)
            expected += [f'arm-start {p} {arm}', f'arm-wait {p} {arm}']
        self.assertEqual(self.board_commands(), expected)
        for spec in config()['schedule']:
            offsets = json.loads((self.evid / f'{ba.tag(*ba.parse_spec(spec))}_offsets.json').read_text())
            self.assertEqual(len(offsets), 2, spec)
        self.assertIn('SESSION_START', r.stdout)
        self.assertIn('WINDOWS_END', r.stdout)

    def test_failed_wait_stops_the_arm_and_continues(self):
        r = self.run_driver('windows', FAIL_WAIT='1 fp16')
        self.assertEqual(r.returncode, 0, r.stderr)
        cmds = self.board_commands()
        i = cmds.index('arm-wait 1 fp16')
        self.assertEqual(cmds[i + 1], 'arm-stop 1 fp16')
        self.assertEqual(cmds[i + 2], 'arm-start 1 i8')
        self.assertIn('WINDOW_SKIPPED 1:fp16', r.stdout)

    def test_usage(self):
        self.assertEqual(self.run_driver('nope').returncode, 2)


class BoardScriptTest(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        self.out = self.tmp / 'out'
        self.env = {**os.environ, 'BASELINE_CONFIG': str(small_config(self.tmp)),
                    'BASELINE_OUT': str(self.out), 'PY': sys.executable, 'PY0': sys.executable}

    def tearDown(self):
        self._d.cleanup()

    def board(self, *args):
        return subprocess.run(['sh', str(BOARD), *args], cwd=ROOT, env=self.env,
                              capture_output=True, text=True, timeout=120)

    def test_idle_arm_round_trip(self):
        r = self.board('arm-start', '1', 'idle')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.out / 'p1_idle.inflight').exists())
        r = self.board('arm-wait', '1', 'idle')
        self.assertEqual(r.returncode, 0, r.stderr + (self.out / 'p1_idle.log').read_text())
        self.assertFalse((self.out / 'p1_idle.inflight').exists())
        arm = json.loads((self.out / 'p1_idle' / 'arm.json').read_text())
        self.assertTrue(arm['complete'])
        self.assertEqual((arm['tag'], arm['kind']), ('p1_idle', 'idle'))
        self.assertLessEqual(arm['span']['start']['perf_ns'], arm['span']['end']['perf_ns'])
        self.assertEqual(arm['config_sha256'], ba.sha256_file(self.env['BASELINE_CONFIG']))
        # a window is never overwritten
        again = self.board('arm-start', '1', 'idle')
        self.assertEqual(again.returncode, 1)
        self.assertIn('never overwritten', again.stderr)

    def test_second_arm_refused_while_one_is_in_flight(self):
        self.out.mkdir()
        (self.out / 'p1_idle.inflight').write_text('1\n')
        r = self.board('arm-start', '1', 'fp16')
        self.assertEqual(r.returncode, 1)
        self.assertIn('in flight', r.stderr)

    def test_wait_without_an_arm_fails(self):
        self.assertEqual(self.board('arm-wait', '1', 'idle').returncode, 1)

    def test_usage(self):
        self.assertEqual(self.board('nope').returncode, 2)


if __name__ == '__main__':
    unittest.main()
