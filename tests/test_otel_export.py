"""Stage 8 (#3): OTLP export of live_eval evidence and its exact-reconstruction
verifier. The windows are real pipeline output (live_eval.capture_loop over a
pipe, as the live_eval tests drive it), so stage_bounds_ns come from real
clock reads; only the board-side capture is replaced by recorded frames."""
import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import otel_export as ox  # noqa: E402
from live_eval import STAGES, epoch_offset  # noqa: E402
from test_live_eval import BurstInvariance, stream_bytes  # noqa: E402

EXPORT = str(ROOT / 'scripts' / 'otel_export.py')


def run_dir(d, windows, meta_over=None):
    meta = {'git_commit': '0' * 40, 'git_dirty': False, 'backend': 'rknn', 'runtime': 'rknnlite',
            'model_sha256': 'a' * 64, 'windows_sha256': 'b' * 64, 'mode': 'run', 'source': 'wav',
            'stage_bounds': {'field': 'windows.jsonl stage_bounds_ns', 'stages': list(STAGES)},
            'epoch_offset': {'start': epoch_offset(), 'end': epoch_offset()}}
    meta.update(meta_over or {})
    d = Path(d)
    (d / 'live_run.json').write_text(json.dumps(meta))
    (d / 'windows.jsonl').write_text(''.join(json.dumps(w) + '\n' for w in windows))
    return d


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.windows = BurstInvariance.run_loop(stream_bytes(80), 0)          # 16 real windows

    def export(self, windows=None, meta_over=None):
        with tempfile.TemporaryDirectory() as t:
            meta, rows = ox.load_run(run_dir(t, windows or self.windows, meta_over))
        return meta, rows, ox.to_otlp_json(ox.build_request(meta, rows))

    def test_reconstructs_every_window_exactly(self):
        meta, rows, otlp = self.export()
        ok, report = ox.verify(meta, rows, otlp)
        self.assertTrue(ok, report)
        self.assertEqual((report['windows'], report['traces'], report['reconstructed_exactly']), (16, 16, 16))
        self.assertEqual(report['spans'], 16 * (len(STAGES) + 1))

    def test_otlp_json_encoding(self):
        _, _, otlp = self.export()
        spans = otlp['resourceSpans'][0]['scopeSpans'][0]['spans']
        root = next(s for s in spans if s['name'] == 'window')
        child = next(s for s in spans if s['name'] == 'inference')
        self.assertRegex(root['traceId'], r'^[0-9a-f]{32}$')               # hex, not protobuf's base64
        self.assertRegex(root['spanId'], r'^[0-9a-f]{16}$')
        self.assertEqual(child['parentSpanId'], root['spanId'])
        self.assertEqual(root['kind'], 1)                                    # SPAN_KIND_INTERNAL, as an integer
        self.assertNotIn('parentSpanId', root)
        res = {a['key']: a['value'] for a in otlp['resourceSpans'][0]['resource']['attributes']}
        self.assertEqual(res['service.name'], {'stringValue': ox.SERVICE})
        self.assertIn('harness.epoch_offset_uncertainty_ns', res)

    def test_resource_carries_the_run_provenance(self):
        prov = {'container_image': 'rkbase:latest', 'wav_sha256': 'c' * 64, 'stream_wav_sha256': 'd' * 64,
                'params_sha256': 'e' * 64, 'capture_binary_sha256': 'f' * 64, 'script_sha256': '1' * 64,
                'frames_sha256': '2' * 64, 'events_sha256': '3' * 64, 'capture_pcm_sha256': '4' * 64}
        _, _, otlp = self.export(meta_over=prov)
        res = {a['key']: a['value'] for a in otlp['resourceSpans'][0]['resource']['attributes']}
        for k, v in prov.items():
            self.assertEqual(res[f'harness.{k}'], {'stringValue': v}, k)
        for k in ('git_commit', 'git_dirty', 'model_sha256', 'windows_sha256'):
            self.assertIn(f'harness.{k}', res)
        lib = {'path': '/usr/lib/librknnrt.so', 'sha256': '5' * 64}
        _, _, otlp = self.export(meta_over={'runtime_library': lib})
        res = {a['key']: a['value'] for a in otlp['resourceSpans'][0]['resource']['attributes']}
        self.assertEqual(json.loads(res['harness.runtime_library']['stringValue']), lib)   # JSON, not repr

    def test_epoch_times_are_monotonic_plus_the_declared_offset(self):
        meta, rows, otlp = self.export()
        off = meta['epoch_offset']['start']['offset_ns']
        req = ox.from_otlp_json(otlp)
        first = req.resource_spans[0].scope_spans[0].spans[0]
        self.assertEqual(first.start_time_unix_nano, rows[0]['t_acquire_ns'] + off)
        self.assertEqual(first.end_time_unix_nano, rows[0]['t_decision_ns'] + off)

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as t:                 # one run: one recorded offset
            meta, rows = ox.load_run(run_dir(t, self.windows))
        a = json.dumps(ox.to_otlp_json(ox.build_request(meta, rows)))
        b = json.dumps(ox.to_otlp_json(ox.build_request(meta, rows)))
        self.assertEqual(a, b)                                   # byte-identical: ids derived, not random

    def test_a_shifted_span_is_caught(self):
        meta, rows, otlp = self.export()
        bad = copy.deepcopy(otlp)
        s = bad['resourceSpans'][0]['scopeSpans'][0]['spans'][3]
        s['startTimeUnixNano'] = str(int(s['startTimeUnixNano']) + 1)
        ok, report = ox.verify(meta, rows, bad)
        self.assertFalse(ok)
        self.assertTrue(any('not monotonic + offset' in p for p in report['problems']), report)
        bad = copy.deepcopy(otlp)
        for a in bad['resourceSpans'][0]['scopeSpans'][0]['spans'][3]['attributes']:
            if a['key'] == 'harness.mono.start_ns':
                a['value']['intValue'] = str(int(a['value']['intValue']) + 1)
        ok, report = ox.verify(meta, rows, bad)
        self.assertFalse(ok)

    def test_a_missing_span_is_caught(self):
        meta, rows, otlp = self.export()
        bad = copy.deepcopy(otlp)
        del bad['resourceSpans'][0]['scopeSpans'][0]['spans'][2]
        ok, report = ox.verify(meta, rows, bad)
        self.assertFalse(ok)
        self.assertTrue(any('stage spans' in p for p in report['problems']), report)

    def test_pre_stage8_runs_are_refused_not_guessed(self):
        old = [{k: v for k, v in w.items() if k != 'stage_bounds_ns'} for w in self.windows]
        with self.assertRaisesRegex(ox.ExportError, 'no exact stage_bounds_ns'):
            self.export(windows=old)
        with self.assertRaisesRegex(ox.ExportError, 'no epoch_offset'):
            self.export(meta_over={'epoch_offset': None})
        rev = copy.deepcopy(self.windows)
        rev[0]['stage_bounds_ns'][1], rev[0]['stage_bounds_ns'][2] = (rev[0]['stage_bounds_ns'][2] + 1,
                                                                      rev[0]['stage_bounds_ns'][1])
        with self.assertRaisesRegex(ox.ExportError, 'not ordered'):
            self.export(windows=rev)

    def test_verify_refuses_unverifiable_evidence_cleanly(self):
        meta, rows, otlp = self.export()
        ok, report = ox.verify({**meta, 'epoch_offset': None}, rows, otlp)
        self.assertFalse(ok)
        self.assertIn('no epoch_offset', report['problems'][0])

    def test_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as t:
            d = run_dir(t, self.windows)
            out, rep = Path(t) / 'otlp.json', Path(t) / 'verify.json'
            subprocess.run([sys.executable, EXPORT, 'export', str(d), '--out', str(out)], check=True,
                           capture_output=True)
            r = subprocess.run([sys.executable, EXPORT, 'verify', str(d), str(out), '--out', str(rep)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(json.loads(rep.read_text())['reconstructed_exactly'], 16)
            (d / 'live_run.json').write_text(json.dumps({'epoch_offset': None}))
            r = subprocess.run([sys.executable, EXPORT, 'export', str(d), '--out', str(out)],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertTrue(re.search('FAIL: .*epoch_offset', r.stderr))


if __name__ == '__main__':
    unittest.main()
