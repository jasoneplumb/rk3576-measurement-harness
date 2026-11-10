"""Issue #104 analysis (scripts/limits_analyze.py) on synthetic data whose
answer is known: the least-squares fit recovers planted coefficients, the
interaction test rejects an interacting workload, shares sum to one and recover
the planted split, M1-M4 pass and fail where they should, Q1/Q2 localize an
effect to the device or the host, the schedule is deterministic and complete,
and the validity rules reject a pin that did not hold."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import limits_analyze as la  # noqa: E402

N_SMALL = 200   # bootstrap replicates in tests


def calls(model, n, seed, noise=0.002, report_rd=True):
    """Synthetic probe rows for one run: model = {t_set, rd, sync, t_get} in us. The
    device time is always inside t_run; the driver reports it only with the perf flag."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        j = lambda v: v * (1 + rng.gauss(0, noise))
        rd, sync = j(model['rd']), j(model['sync'])
        out.append({'iteration': i, 't_set_us': j(model['t_set']), 't_get_us': j(model['t_get']),
                    'run_duration_us': rd if report_rd else None, 't_run_us': rd + sync})
    return out


def invocation(p, w, npu, ddr, model, cpu=la.REF_CPU, io='normal', perf='on', variant='main', valid=True, seed=0):
    rows = []
    for run in range(3):
        for r in calls(model, 21, seed * 7 + run, report_rd=perf == 'on'):
            r['run'] = run
            rows.append(r)
    return {'pass': p, 'workload': w, 'npu': npu, 'ddr': ddr, 'cpu': cpu, 'io': io, 'perf': perf,
            'variant': variant, 'id': f'{p}{w}{npu}{ddr}{cpu}{io}{perf}{variant}', 'boot_id': 'boot-a',
            'integrity': {'valid': valid}, 'runs': la.run_medians(rows)}


def run_duration(npu, ddr, a, b, c, d=0.0):
    x, y = la.REF_NPU / npu, la.REF_DDR / ddr
    return a + b * x + c * y + d * x * y


def workload_grid(w, a, b, c, d=0.0, sync=100.0, t_set=50.0, t_get=30.0, zc_set=None, zc_get=None,
                  cpu_low_sync=None, perf_off_scale=1.0, ddr_levels=la.DDR_MHZ, low_ddr_dm=None):
    """Every invocation a workload has in the registered schedule, both passes."""
    out, seed = [], hash(w) % 1000
    for p in la.PASSES:
        for npu in la.NPU_MHZ:
            for ddr in ddr_levels:
                seed += 1
                m = {'rd': run_duration(npu, ddr, a, b, c, d), 'sync': sync, 't_set': t_set, 't_get': t_get}
                if low_ddr_dm and ddr == min(ddr_levels):
                    m.update({'t_set': t_set * low_ddr_dm, 't_get': t_get * low_ddr_dm})
                out.append(invocation(p, w, npu, ddr, m, seed=seed))
        ref = {'rd': run_duration(950, 2736, a, b, c, d), 'sync': sync, 't_set': t_set, 't_get': t_get}
        out.append(invocation(p, w, 950, 2736, {**ref, 'sync': sync * perf_off_scale}, perf='off', seed=seed + 50))
        out.append(invocation(p, w, 950, 2736, {**ref, 't_set': zc_set if zc_set is not None else t_set,
                                                't_get': zc_get if zc_get is not None else t_get},
                              io='zerocopy', seed=seed + 60))
        out.append(invocation(p, w, 950, 2736, {**ref, 'sync': cpu_low_sync or sync}, cpu=la.CPU_LOW_MHZ,
                              seed=seed + 70))
    return out


def registered(m1=True, m2=True, m3=True, m4=True):
    """Anchors whose planted behaviour passes (or fails) each manipulation check."""
    inv = []
    inv += workload_grid('compute', a=50, b=2000 if m1 else 200, c=100)
    inv += workload_grid('memory', a=50, b=100, c=1500 if m2 else 10)
    inv += workload_grid('sync', a=5, b=1, c=1, sync=120)
    if not m3:   # sync grows with the NPU clock period: not invariant
        inv = [r for r in inv if r['workload'] != 'sync']
        for p in la.PASSES:
            for npu in la.NPU_MHZ:
                for ddr in la.DDR_MHZ:
                    inv.append(invocation(p, 'sync', npu, ddr, {'rd': 6, 'sync': 120 * la.REF_NPU / npu,
                                                                't_set': 10, 't_get': 10}, seed=npu + ddr))
    inv += workload_grid('datamove', a=200, b=50, c=100, t_set=5000, t_get=4000,
                         zc_set=500 if m4 else 3000, zc_get=300 if m4 else 2000)
    return inv


class Fit(unittest.TestCase):
    def test_lstsq_recovers_plane(self):
        pts = [(n, d) for n in la.NPU_MHZ for d in la.DDR_MHZ]
        vals = [run_duration(n, d, 10, 200, 300) for n, d in pts]
        f = la.fit(pts, vals)
        for k, want in (('a', 10), ('b', 200), ('c', 300), ('d', 0)):
            self.assertAlmostEqual(f[k], want, places=6)
        self.assertAlmostEqual(f['t_ref_fit'], 510, places=6)
        self.assertTrue(all(abs(r) < 1e-6 for r in f['residuals']))

    def test_singular_design_raises(self):
        with self.assertRaises(ValueError):
            la.lstsq([[1.0, 1.0], [1.0, 1.0]], [1.0, 2.0])

    def test_interaction_rejects_additive_model(self):
        idx = la.index(workload_grid('compute', a=50, b=1000, c=100, d=600))
        f = la.workload_fit(idx, 'compute', 'run_duration', la.DDR_MHZ, N_SMALL)
        self.assertTrue(f['fitted'])
        self.assertTrue(f['interacting'], f['interaction_share'])

    def test_additive_workload_not_interacting(self):
        idx = la.index(workload_grid('compute', a=50, b=1000, c=100))
        f = la.workload_fit(idx, 'compute', 'run_duration', la.DDR_MHZ, N_SMALL)
        self.assertFalse(f['interacting'])
        self.assertAlmostEqual(f['b'], 1000, delta=20)

    def test_incomplete_grid_not_fitted(self):
        inv = [r for r in workload_grid('compute', 50, 1000, 100) if r['npu'] in (950, 700)]
        f = la.workload_fit(la.index(inv), 'compute', 'run_duration', la.DDR_MHZ, N_SMALL)
        self.assertFalse(f['fitted'])


class Shares(unittest.TestCase):
    def test_shares_recover_planted_split(self):
        idx = la.index(workload_grid('resnet50', a=1000, b=6000, c=2000, sync=500, t_set=300, t_get=200))
        s = la.shares(idx, 'resnet50', la.DDR_MHZ, N_SMALL)['point']
        total = 1000 + 6000 + 2000 + 500 + 500
        self.assertAlmostEqual(s['compute_share'], 6000 / total, delta=0.01)
        self.assertAlmostEqual(s['memory_share'], 2000 / total, delta=0.01)
        self.assertAlmostEqual(s['sync_share'], 500 / total, delta=0.01)
        self.assertAlmostEqual(s['data_movement_share'], 500 / total, delta=0.01)
        self.assertAlmostEqual(sum(v for k, v in s.items() if k.endswith('_share')), 1.0, places=9)

    def test_invalid_invocations_excluded(self):
        inv = workload_grid('resnet50', a=1000, b=6000, c=2000)
        for r in inv:
            if r['npu'] == 950 and r['ddr'] == 2736:
                r['integrity']['valid'] = False
        with self.assertRaises(ValueError):
            la.shares(la.index(inv), 'resnet50', la.DDR_MHZ, N_SMALL)


class Checks(unittest.TestCase):
    def results(self, inv):
        return {k: v['result'] for k, v in la.checks(la.index(inv), la.DDR_MHZ).items()}

    def test_all_pass(self):
        self.assertEqual(set(self.results(registered()).values()), {'PASS'})

    def test_each_check_fails_alone(self):
        names = ('M1_npu_pin_effective', 'M2_ddr_pin_effective_npu_side', 'M3_sync_invariant',
                 'M4_zerocopy_removes_data_movement')
        for i, name in enumerate(names):
            flags = [True] * 4
            flags[i] = False
            res = self.results(registered(*flags))
            self.assertEqual(res[name], 'FAIL', (name, res))
            self.assertEqual([v for k, v in res.items() if k != name], ['PASS'] * 3, (name, res))

    def test_missing_evidence_fails(self):
        inv = [r for r in registered() if r['workload'] != 'compute']
        self.assertEqual(self.results(inv)['M1_npu_pin_effective'], 'FAIL')


class Localization(unittest.TestCase):
    def split(self, device_ms, host_ms):
        inv = []
        for p in la.PASSES:
            base = {'rd': 20000, 'sync': 1000, 't_set': 3000, 't_get': 1000}
            slow = {'rd': 20000 + device_ms * 1000, 'sync': 1000, 't_set': 3000 + host_ms * 1000, 't_get': 1000}
            inv.append(invocation(p, 'resnet50', 950, 1320, slow, seed=p))
            inv.append(invocation(p, 'resnet50', 950, 2736, base, seed=10 + p))
        return la.effect_split(la.index(inv), la.key('resnet50', 950, 1320), la.key('resnet50', 950, 2736), N_SMALL)

    def test_device(self):
        s = self.split(6.5, 0.5)
        self.assertEqual(s['localization'], 'device')
        self.assertAlmostEqual(s['delta_us']['run_duration'], 6500, delta=200)

    def test_host(self):
        self.assertEqual(self.split(0.5, 6.5)['localization'], 'host')

    def test_split(self):
        self.assertEqual(self.split(3.5, 3.5)['localization'], 'split')

    def test_no_effect(self):
        self.assertEqual(self.split(0, 0)['localization'], 'no_resolved_effect')


class Report(unittest.TestCase):
    def test_statuses(self):
        inv = registered() + workload_grid('resnet50', a=1000, b=6000, c=2000, d=0)
        inv += workload_grid('kws', a=100, b=400, c=50, d=300)        # interacting
        rep = la.analyze(inv, la.DDR_MHZ, N_SMALL)
        self.assertEqual(rep['workloads']['resnet50']['status'], 'shares')
        self.assertIsNotNone(rep['workloads']['resnet50']['shares'])
        self.assertTrue(rep['workloads']['kws']['status'].startswith('interacting'))
        self.assertTrue(rep['workloads']['tiny_cnn']['status'].startswith('not fitted'))
        self.assertTrue(rep['question_answered']['answered'])
        self.assertIn('driver-reported', rep['labels']['run_duration'])

    def test_m1_fail_means_inseparable(self):
        rep = la.analyze(registered(m1=False) + workload_grid('resnet50', 1000, 6000, 2000), la.DDR_MHZ, N_SMALL)
        self.assertTrue(rep['workloads']['resnet50']['status'].startswith('inseparable'))
        self.assertNotIn('shares', rep['workloads']['resnet50'])

    def test_perf_flag_perturbation(self):
        rep = la.analyze(workload_grid('resnet50', 1000, 6000, 2000, sync=2000, perf_off_scale=0.5), la.DDR_MHZ,
                         N_SMALL)
        self.assertTrue(rep['workloads']['resnet50']['perf_flag_perturbs'])
        rep = la.analyze(workload_grid('resnet50', 1000, 6000, 2000), la.DDR_MHZ, N_SMALL)
        self.assertFalse(rep['workloads']['resnet50']['perf_flag_perturbs'])

    def test_cpu_and_zerocopy_sensitivity(self):
        inv = workload_grid('kws', 100, 400, 50, sync=200, cpu_low_sync=400, t_set=100, t_get=100, zc_set=20,
                            zc_get=5)
        e = la.analyze(inv, la.DDR_MHZ, N_SMALL)['workloads']['kws']
        self.assertAlmostEqual(e['cpu_sensitivity_1008_over_2208']['sync']['ratio'], 2.0, delta=0.05)
        self.assertAlmostEqual(e['zerocopy']['data_movement_removed_reference']['ratio'], 0.125, delta=0.01)


class Predictions(unittest.TestCase):
    def report(self, small_sync, large_rd, c=2000):
        inv = registered()
        inv += workload_grid('tiny_cnn', a=100, b=200, c=50, sync=small_sync, t_set=150, t_get=50)
        inv += workload_grid('kws', a=100, b=200, c=50, sync=small_sync, t_set=150, t_get=50)
        inv += workload_grid('resnet50', a=large_rd / 3, b=large_rd / 3, c=c, sync=1000, t_set=2000, t_get=500)
        inv += workload_grid('mnv2_fp16', a=large_rd / 3, b=large_rd / 3, c=c, sync=1000, t_set=2000, t_get=500)
        return la.analyze(inv, la.DDR_MHZ, N_SMALL)['predictions']

    def test_registered_hypotheses_hold(self):
        p = self.report(small_sync=800, large_rd=20000)
        self.assertEqual({k: v['result'] for k, v in p.items()},
                         {'P1_small_models_host_dominated': 'PASS', 'P2_large_models_device_dominated': 'PASS',
                          'P3_resnet50_run_duration_has_memory_component': 'PASS'})
        split = p['P1_small_models_host_dominated']['splits']['kws']
        self.assertAlmostEqual(split['host_share'] + split['device_share'], 1.0, places=9)

    def test_reversed_dominance_fails(self):
        p = self.report(small_sync=10, large_rd=500, c=0)
        self.assertEqual(p['P1_small_models_host_dominated']['result'], 'FAIL')
        self.assertEqual(p['P2_large_models_device_dominated']['result'], 'FAIL')
        self.assertNotEqual(p['P3_resnet50_run_duration_has_memory_component']['result'], 'PASS')

    def test_missing_workload_not_testable(self):
        p = la.analyze(registered(), la.DDR_MHZ, N_SMALL)['predictions']
        self.assertEqual(p['P1_small_models_host_dominated']['result'], 'NOT TESTABLE')

    def test_two_boots_not_answered(self):
        inv = registered()
        inv[0]['boot_id'] = 'boot-b'
        rep = la.analyze(inv, la.DDR_MHZ, N_SMALL)
        self.assertFalse(rep['question_answered']['single_boot'])
        self.assertFalse(rep['question_answered']['answered'])


class Schedule(unittest.TestCase):
    def test_deterministic_complete_unique(self):
        a, b = la.schedule(104), la.schedule(104)
        self.assertEqual(a, b)
        self.assertNotEqual(a, la.schedule(105))
        ids = [line.split()[-1] for line in a]
        self.assertEqual(len(ids), len(set(ids)))
        per_pass = {p: sorted(' '.join(line.split()[1:-1]) for line in a if line.split()[0] == str(p))
                    for p in la.PASSES}
        self.assertEqual(per_pass[1], per_pass[2])
        n_wl = len(la.WORKLOADS)
        grid = len(la.NPU_MHZ) * len(la.DDR_MHZ)
        # grid + perf-off + zero-copy at the reference + zero-copy at the low DDR + A72 1008 + Q2 pair
        self.assertEqual(len(per_pass[1]), grid * n_wl + 4 * n_wl + 2)

    def test_cells_contiguous(self):
        """Each cell's invocations run back to back (one pin + settle per cell)."""
        lines = [line.split() for line in la.schedule(104) if line.startswith('1 ')]
        seen, last = set(), None
        for f in lines:
            if f[1] != last:
                self.assertNotIn(f[1], seen)
                seen.add(f[1])
                last = f[1]

    def test_ddr_534_option(self):
        lines = la.schedule(104, la.ddr_levels(True))
        self.assertTrue(any(line.split()[3] == '534' for line in lines))
        zc_low = [line for line in lines if ' zerocopy ' in line and line.split()[3] == '534']
        self.assertTrue(zc_low)
        self.assertFalse(any(line.split()[3] == '534' for line in la.schedule(104)))

    def test_workload_args(self):
        args = la.workload_args('resnet50')
        self.assertIn('--atol 0.06 --rtol 0.0 --check tolerance', args)
        self.assertIn('--check top1', la.workload_args('mnv2_i8'))

    def test_tiny_cnn_tolerance_is_the_harness_default(self):
        import benchmark
        self.assertEqual((la.WORKLOADS['tiny_cnn']['atol'], la.WORKLOADS['tiny_cnn']['rtol']),
                         (benchmark.RKNN_DEFAULT_ATOL, benchmark.RKNN_DEFAULT_RTOL))


class Validity(unittest.TestCase):
    """load_invocation over files in the board script's format."""
    LINE = '1 N500_D1320_C2208 500 1320 2208 sync normal on main p1_x'

    def write(self, d, rows=None, pre=None, post=None, dirty=False, meta=None, no_prereg=False):
        clocks = {'npu': {'cur_freq': '500000000', 'min_freq': '500000000', 'max_freq': '500000000'},
                  'ddr': {'cur_freq': '1320000000', 'min_freq': '1320000000', 'max_freq': '1320000000'},
                  'a72': {'scaling_cur_freq': '2208000', 'scaling_min_freq': '2208000',
                          'scaling_max_freq': '2208000'}, 'soc_temp_mc': 51000}
        if rows is None:
            rows = []
            for run in range(3):
                for i in range(200):
                    rows.append({'run': run, 'iteration': i, 't_set_us': 10.0, 't_run_us': 200.0, 't_get_us': 5.0,
                                 'run_duration_us': 80, 'cpu_before': 4, 'cpu_after': 4,
                                 'cpu_khz_before': 2208000, 'cpu_khz_after': 2208000,
                                 'npu_hz_before': 500000000, 'npu_hz_after': 500000000,
                                 'ddr_hz_before': 1320000000, 'ddr_hz_after': 1320000000, 'correct': True})
        (d / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (d / 'meta.json').write_text(json.dumps(meta or {'warmup': 30, 'iterations': 200, 'repeats': 3,
                                                         'io': 'normal', 'perf': True, 'all_correct': True,
                                                         'cpus_allowed': [4, 5, 6, 7]}))
        (d / 'clocks_pre.json').write_text(json.dumps(pre or clocks))
        (d / 'clocks_post.json').write_text(json.dumps(post or clocks))
        (d / 'provenance.json').write_text(json.dumps({'git_dirty': dirty, 'corun': False,
                                                      'preregistration_blob': None if no_prereg else 'abc123'}))
        return rows, clocks

    def load(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            self.write(Path(t), **kw)
            return la.load_invocation(Path(t), self.LINE)

    def test_valid(self):
        rec = self.load()
        self.assertTrue(rec['integrity']['valid'], rec['integrity'])
        self.assertEqual(rec['runs'][0]['sync'], 120.0)
        self.assertEqual(rec['runs'][0]['data_movement'], 15.0)

    def test_pin_not_held(self):
        with tempfile.TemporaryDirectory() as t:
            rows, clocks = self.write(Path(t))
            rows[5]['npu_hz_after'] = 950000000            # one call saw the NPU leave the pin
            self.write(Path(t), rows=rows)
            rec = la.load_invocation(Path(t), self.LINE)
        self.assertFalse(rec['integrity']['pin_held_every_call'])
        self.assertFalse(rec['integrity']['valid'])

    def test_post_snapshot_not_pinned(self):
        with tempfile.TemporaryDirectory() as t:
            _, clocks = self.write(Path(t))
            post = json.loads(json.dumps(clocks))
            post['ddr']['cur_freq'] = '2736000000'
            self.write(Path(t), post=post)
            rec = la.load_invocation(Path(t), self.LINE)
        self.assertFalse(rec['integrity']['pin_held_after'])
        self.assertFalse(rec['integrity']['valid'])

    def test_run_without_committed_preregistration_invalid(self):
        rec = self.load(no_prereg=True)
        self.assertFalse(rec['integrity']['preregistration_committed'])
        self.assertFalse(rec['integrity']['valid'])

    def test_dirty_tree_invalid(self):
        self.assertFalse(self.load(dirty=True)['integrity']['valid'])

    def test_incomplete_rows_invalid(self):
        with tempfile.TemporaryDirectory() as t:
            rows, _ = self.write(Path(t))
            self.write(Path(t), rows=rows[:-1])
            rec = la.load_invocation(Path(t), self.LINE)
        self.assertFalse(rec['integrity']['rows_complete'])

    def test_missing_invocation_is_a_finding(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / 'schedule.txt').write_text(self.LINE + '\n')
            out = la.load_runs(t)
        self.assertFalse(out[0]['integrity']['valid'])
        self.assertIn('error', out[0])


if __name__ == '__main__':
    unittest.main()
