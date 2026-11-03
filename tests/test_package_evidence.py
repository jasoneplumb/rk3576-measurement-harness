"""package_evidence: defaults unchanged; explicit source root / unverified
directories / extra files produce a checksummed bundle, and the recompute gate
still rejects tampered verified evidence."""
import contextlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_evidence
from test_recompute import make_results


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        package_evidence.main(argv)
    return json.loads(out.getvalue())


class TestPackageEvidence(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.src = Path(self._tmp.name) / 'src'
        self.out = Path(self._tmp.name) / 'out'
        (self.src / 'verified').mkdir(parents=True)
        make_results(self.src / 'verified')
        raw = self.src / 'raw' / 'sub'
        raw.mkdir(parents=True)
        (raw / 'a.bin').write_bytes(b'abc')
        (self.src / 'raw' / 'rows.jsonl').write_text('{}\n')
        (self.src / 'analysis.json').write_text('{"k": 1}')

    def bundle_names(self, info):
        with tarfile.open(info['bundle']) as tar:
            names = {m.name.split('/', 1)[1] for m in tar.getmembers()}
            member = next(m for m in tar.getmembers()
                          if m.name.endswith('bundle_manifest.json'))
            return json.loads(tar.extractfile(member).read()), names

    def test_explicit_inputs_bundle_and_manifest(self):
        info = run(['verified', '--unverified', 'raw', '--extra', 'analysis.json',
                    '--source-root', str(self.src), '--out-dir', str(self.out),
                    '--no-default-extras'])
        manifest, names = self.bundle_names(info)
        self.assertIn('verified/ort_samples.jsonl', names)
        self.assertIn('raw/sub/a.bin', names)
        self.assertIn('analysis.json', names)
        self.assertEqual(info['file_count'], 5)
        self.assertEqual(manifest['not_recompute_verified'], ['raw'])
        digest, fname = Path(info['bundle'] + '.sha256').read_text().split()
        self.assertEqual(digest, info['sha256'])
        self.assertEqual(fname, Path(info['bundle']).name)

    def test_no_unverified_means_no_manifest_key(self):
        info = run(['verified', '--source-root', str(self.src),
                    '--out-dir', str(self.out), '--no-default-extras'])
        manifest, _ = self.bundle_names(info)
        self.assertNotIn('not_recompute_verified', manifest)

    def test_tampered_verified_dir_is_rejected(self):
        p = self.src / 'verified' / 'ort_summary.json'
        s = json.loads(p.read_text())
        s['run_reports'][0]['stages']['inference_us']['median_us'] += 1.0
        p.write_text(json.dumps(s))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            package_evidence.main(['verified', '--source-root', str(self.src),
                                   '--out-dir', str(self.out)])
        self.assertFalse(self.out.exists())

    def test_missing_unverified_or_extra_fails(self):
        for flag, val in [('--unverified', 'nope'), ('--extra', 'nope.json')]:
            with self.assertRaises(SystemExit):
                package_evidence.main(['verified', flag, val,
                                       '--source-root', str(self.src),
                                       '--out-dir', str(self.out)])

    def test_paths_outside_source_root_fail_cleanly(self):
        for flag, val in [('--extra', str(self.src / 'analysis.json')),
                          ('--unverified', '../src/raw'),
                          ('--extra', '../src/analysis.json')]:
            with self.assertRaises(SystemExit):
                package_evidence.main(['verified', flag, val,
                                       '--source-root', str(self.src),
                                       '--out-dir', str(self.out)])

        with self.assertRaises(SystemExit):
            package_evidence.main([str(self.src / 'verified'),
                                   '--source-root', str(self.src),
                                   '--out-dir', str(self.out)])

    def test_missing_positional_dir_fails_in_explicit_mode(self):
        with self.assertRaises(SystemExit):
            package_evidence.main(['verified', 'verifed_typo', '--extra', 'analysis.json',
                                   '--source-root', str(self.src),
                                   '--out-dir', str(self.out)])

    def test_symlink_in_unverified_tree_fails(self):
        (self.src / 'raw' / 'link').symlink_to(self.src / 'analysis.json')
        with self.assertRaises(SystemExit):
            package_evidence.main(['verified', '--unverified', 'raw',
                                   '--source-root', str(self.src),
                                   '--out-dir', str(self.out)])


if __name__ == '__main__':
    unittest.main()
