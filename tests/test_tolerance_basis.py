"""A stale tolerance justification must never be embedded as if it justified
the currently enforced tolerance."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from benchmark import RKNN_DEFAULT_ATOL, RKNN_DEFAULT_RTOL, load_tolerance_basis


def write_basis(tmpdir, atol, rtol):
    p = Path(tmpdir) / 'tolerance_justification.json'
    p.write_text(json.dumps({'rknn_default_atol': atol, 'rknn_default_rtol': rtol,
                             'fp16_emulation_max_abs_dev': 5e-6}))
    return str(p)


class TestToleranceBasis(unittest.TestCase):
    def test_missing_file_returns_heuristic_note(self):
        basis = load_tolerance_basis('rknn', path='/nonexistent/justification.json')
        self.assertIn('heuristic defaults', basis)

    def test_current_file_embedded_verbatim(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_basis(tmp, RKNN_DEFAULT_ATOL, RKNN_DEFAULT_RTOL)
            basis = load_tolerance_basis('rknn', path=p)
            self.assertEqual(basis['rknn_default_atol'], RKNN_DEFAULT_ATOL)
            self.assertNotIn('stale', basis)

    def test_stale_file_fails_rknn_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_basis(tmp, RKNN_DEFAULT_ATOL * 10, RKNN_DEFAULT_RTOL)
            with self.assertRaises(SystemExit):
                load_tolerance_basis('rknn', path=p)

    def test_stale_file_flagged_on_ort_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_basis(tmp, RKNN_DEFAULT_ATOL, RKNN_DEFAULT_RTOL * 2)
            basis = load_tolerance_basis('ort', path=p)
            self.assertTrue(basis['stale'])
            self.assertIn('recorded', basis)


class TestWorkloadToleranceBasis(unittest.TestCase):
    """Per-workload justifications (prepare_resnet50/prepare_kws) are checked
    against the tolerance the run actually enforces, per backend."""
    BASIS = {'atol': 3e-4, 'rtol': 0.0, 'ort_atol': 1e-5, 'ort_rtol': 1e-5}

    def write(self, tmpdir, basis):
        p = Path(tmpdir) / 'kws_tolerance_justification.json'
        p.write_text(json.dumps(basis))
        return str(p)

    def test_matching_rknn_and_ort_tolerances_embedded(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(tmp, self.BASIS)
            self.assertEqual(load_tolerance_basis('rknn', p, 3e-4, 0.0)['atol'], 3e-4)
            self.assertNotIn('stale', load_tolerance_basis('ort', p, 1e-5, 1e-5))

    def test_rknn_mismatch_fails(self):
        # e.g. a widened --atol must not be presented as justified
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(tmp, self.BASIS)
            with self.assertRaisesRegex(SystemExit, 'enforces 0.0005/0.0'):
                load_tolerance_basis('rknn', p, 5e-4, 0.0)

    def test_ort_without_ort_keys_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.write(tmp, {'atol': 0.06, 'rtol': 0.0})  # resnet50 format
            basis = load_tolerance_basis('ort', p, 1e-5, 1e-5)
            self.assertTrue(basis['stale'])
            self.assertEqual(basis['recorded']['atol'], 0.06)


if __name__ == '__main__':
    unittest.main()
