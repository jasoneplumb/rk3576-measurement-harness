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


if __name__ == '__main__':
    unittest.main()
