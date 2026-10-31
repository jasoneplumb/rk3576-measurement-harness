"""The ImageNetV2 corpus rule and evaluator wiring for MobileNetV2 (issue #38).

The selection rule is committed, so these tests pin it: the subsets must be
class-balanced, deterministic without an RNG, and disjoint by construction.
They also pin that the evaluator reuses KWS Stage 2's statistics rather than
reimplementing them -- if those diverge, the two workloads stop being
comparable on the pre-registered rules.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np

import corpus_eval as ce
import mobilenetv2_corpus as mc
import mobilenetv2_eval as me


def member(cls, name, root='imagenetv2-matched-frequency-format-val'):
    return f'{root}/{cls}/{name}'


class TestClassMembers(unittest.TestCase):
    def test_groups_by_class_and_sorts_by_basename(self):
        names = [member(7, 'c.jpeg'), member(7, 'a.jpeg'), member(3, 'b.jpeg')]
        got = mc.class_members(names)
        self.assertEqual(sorted(got), [3, 7])
        self.assertEqual([n.split('/')[-1] for n in got[7]], ['a.jpeg', 'c.jpeg'])

    def test_ignores_directories_and_non_images(self):
        names = ['root/', member(1, ''), member(1, 'notes.txt'), member(1, 'x.jpeg')]
        self.assertEqual(mc.class_members(names), {1: [member(1, 'x.jpeg')]})

    def test_ignores_non_numeric_class_directories(self):
        self.assertEqual(mc.class_members([member('train', 'x.jpeg')]), {})

    def test_accepts_the_archives_extensions(self):
        names = [member(0, 'a.jpeg'), member(1, 'b.jpg'), member(2, 'c.PNG')]
        self.assertEqual(sorted(mc.class_members(names)), [0, 1, 2])


class TestChoose(unittest.TestCase):
    BY_CLASS = {c: [member(c, f'{i}.jpeg') for i in range(mc.PER_CLASS)] for c in range(20)}

    def test_takes_the_requested_rank_of_every_class(self):
        picked = mc.choose(self.BY_CLASS, rank=0)
        self.assertEqual(len(picked), 20)
        self.assertEqual({c for c, _ in picked}, set(range(20)))
        self.assertTrue(all(n.endswith('0.jpeg') for _, n in picked))

    def test_stride_subsamples_the_label_space_uniformly(self):
        picked = mc.choose(self.BY_CLASS, rank=1, stride=5)
        self.assertEqual([c for c, _ in picked], [0, 5, 10, 15])

    def test_refuses_a_rank_the_class_does_not_have(self):
        with self.assertRaisesRegex(SystemExit, 'need rank'):
            mc.choose({0: [member(0, 'a.jpeg')]}, rank=3)


class TestCommittedRule(unittest.TestCase):
    def test_subsets_are_disjoint_by_construction(self):
        # Different ranks within a class is what makes overlap impossible; if
        # someone ever sets them equal, this test is the tripwire.
        self.assertNotEqual(mc.EVAL_RANK, mc.CAL_RANK)

    def test_rule_fits_the_matched_frequency_archive(self):
        self.assertEqual(mc.PER_CLASS, 10)
        self.assertEqual(mc.N_CLASSES, 1000)
        for rank in (mc.EVAL_RANK, mc.CAL_RANK):
            self.assertLess(rank, mc.PER_CLASS)

    def test_expected_subset_sizes(self):
        by_class = {c: [member(c, f'{i}.jpeg') for i in range(mc.PER_CLASS)]
                    for c in range(mc.N_CLASSES)}
        ev = mc.choose(by_class, mc.EVAL_RANK)
        cal = mc.choose(by_class, mc.CAL_RANK, mc.CAL_CLASS_STRIDE)
        self.assertEqual(len(ev), 1000)
        self.assertEqual(len(cal), mc.N_CLASSES // mc.CAL_CLASS_STRIDE)
        self.assertEqual({n for _, n in ev} & {n for _, n in cal}, set())

    def test_source_is_pinned_to_a_dataset_revision(self):
        self.assertRegex(mc.HF_REVISION, r'^[0-9a-f]{40}$')
        self.assertRegex(mc.ARCHIVE_SHA256, r'^[0-9a-f]{64}$')
        self.assertIn(mc.HF_REVISION, mc.ARCHIVE_URL)


class TestStatisticsAreShared(unittest.TestCase):
    """The pre-registered statistics must be one implementation, not two."""

    def test_evaluator_reuses_kws_stage2_statistics(self):
        for name in ('wilson_interval', 'mcnemar_exact', 'accuracy', 'paired',
                     'clip_tolerance', 'contract_l', 'per_clip', 'run_corpus', 'proportion'):
            self.assertIs(getattr(me, name), getattr(ce, name), name)


class TestContractArtifactGuard(unittest.TestCase):
    """A contract may only be applied to the artifacts it was derived from.

    The digest function is injected, so these run without `artifacts/`, which
    is gitignored and absent in CI.
    """

    def test_refuses_a_contract_registered_against_other_artifacts(self):
        with self.assertRaisesRegex(SystemExit, 'regenerate the contract'):
            me.check_contract_artifacts({'eval_npy_sha256': '0' * 64},
                                        digest=lambda p: 'f' * 64)

    def test_accepts_a_contract_whose_digests_still_match(self):
        want = 'a' * 64
        got = me.check_contract_artifacts({'eval_npy_sha256': want},
                                          digest=lambda p: want)
        self.assertEqual(got, {str(me.EVAL_NPY): want})

    def test_ignores_fields_the_contract_does_not_record(self):
        # An older contract without these keys must not be rejected outright;
        # only a recorded-and-mismatched digest is a failure.
        self.assertEqual(me.check_contract_artifacts({}, digest=lambda p: None), {})

    def test_a_missing_artifact_is_stale_not_a_traceback(self):
        # An artifact we cannot hash is unverifiable, so it must fail the same
        # explanatory way a mismatch does.
        stale = me.stale_digests({me.EVAL_NPY: '0' * 64}, digest=lambda p: None)
        self.assertEqual(stale[str(me.EVAL_NPY)]['now'], 'missing')

    def test_real_digest_helper_returns_none_for_an_absent_file(self):
        self.assertIsNone(me.digest_or_none(Path('does/not/exist.npy')))


class TestVariantModelIdentity(unittest.TestCase):
    """RKNN exports are not byte-reproducible, so the registered SHA must be
    enforced, not merely self-consistent across run directories."""

    def _run_dir(self, root, name, model_sha, images=2, passes=1):
        d = Path(root) / name
        d.mkdir(parents=True)
        (d / me.RUN).write_text(json.dumps({
            'model_sha256': model_sha, 'images': images, 'passes': passes}))
        (d / me.ROWS).write_text(''.join(json.dumps(
            {'pass': p, 'index': i, 'top1': 0, 'output': [1.0, 0.0],
             'inference_us': 1.0}) + '\n'
            for p in range(passes) for i in range(images)))
        return d

    def test_rejects_a_run_of_an_unregistered_model(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            d = self._run_dir(root, 'r', 'a' * 64)
            with self.assertRaisesRegex(SystemExit, 'not the registered'):
                me.variant([d], expected_sha='b' * 64)

    def test_accepts_the_registered_model(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            d = self._run_dir(root, 'r', 'a' * 64)
            v, _ = me.variant([d], expected_sha='a' * 64)
            self.assertEqual(v['model_sha256'], 'a' * 64)

    def test_still_rejects_runs_that_mix_models(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            d1 = self._run_dir(root, 'r1', 'a' * 64)
            d2 = self._run_dir(root, 'r2', 'b' * 64)
            with self.assertRaisesRegex(SystemExit, 'mix model SHAs'):
                me.variant([d1, d2])


class TestLoadInputs(unittest.TestCase):
    def test_rejects_the_wrong_tensor_shape(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / 'x.npy'
            np.save(bad, np.zeros((2, 1, 49, 10), np.float32))   # a KWS feature stack
            with self.assertRaisesRegex(SystemExit, r'expected \(n, 3, 224, 224\)'):
                me.load_inputs(bad)

    def test_accepts_the_image_tensor_shape(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / 'x.npy'
            np.save(good, np.zeros((2, 3, 224, 224), np.float32))
            self.assertEqual(me.load_inputs(good).shape, (2, 3, 224, 224))


if __name__ == '__main__':
    unittest.main()
