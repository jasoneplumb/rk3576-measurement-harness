"""The independent recomputation must agree with the harness's own statistics
on real structure, and must catch a tampered summary."""
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np

import benchmark
import recompute_summary


class FakeBackend:
    def __init__(self):
        self.output = np.zeros((1, 4, 1, 1), np.float32)

    def infer(self, x):
        return self.output

    def close(self):
        pass


def make_results(tmpdir, iterations=7, repeats=2):
    x = np.zeros((1, 3, 32, 32), np.float32)
    ref = np.zeros((1, 4, 1, 1), np.float32)
    rows, reports = benchmark.run_measurement(
        FakeBackend(), 'ort', x, ref, 1, iterations, repeats,
        atol=1e-5, rtol=1e-5, trace=uuid.uuid4().hex)
    medians = [r['stages']['inference_us']['median_us'] for r in reports]
    summary = {'iterations': iterations, 'repeats': repeats,
               'all_correct': all(r['correct'] for r in rows),
               'run_reports': reports,
               'run_inference_median_us': medians,
               'run_median_range_us': max(medians) - min(medians)}
    d = Path(tmpdir)
    (d / 'ort_samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (d / 'ort_summary.json').write_text(json.dumps(summary))
    return d


class TestRecompute(unittest.TestCase):
    def test_agrees_with_harness_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            ok, mismatches = recompute_summary.verify(d)
            self.assertTrue(ok, mismatches)

    def test_detects_tampered_median(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            summary = json.loads((d / 'ort_summary.json').read_text())
            summary['run_reports'][0]['stages']['inference_us']['median_us'] += 1.0
            (d / 'ort_summary.json').write_text(json.dumps(summary))
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('median' in m for m in mismatches), mismatches)

    def test_detects_missing_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            lines = (d / 'ort_samples.jsonl').read_text().splitlines()
            (d / 'ort_samples.jsonl').write_text('\n'.join(lines[:-1]) + '\n')
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)

    def test_detects_all_correct_lie(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_results(tmp)
            rows = [json.loads(l) for l in (d / 'ort_samples.jsonl').read_text().splitlines()]
            rows[0]['correct'] = False
            (d / 'ort_samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            ok, mismatches = recompute_summary.verify(d)
            self.assertFalse(ok)
            self.assertTrue(any('all_correct' in m for m in mismatches), mismatches)


if __name__ == '__main__':
    unittest.main()
