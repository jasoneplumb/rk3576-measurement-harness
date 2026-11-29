"""Issue #104 analysis (scripts/limits_analyze.py) on synthetic data whose
answer is known: the least-squares fit recovers planted coefficients, the
interaction test rejects an interacting workload, shares sum to one and recover
the planted split (synchronization = the perf-off t_run intercept), M1-M4 pass
and fail where they should, Q1/Q2 localize an effect to t_run or to data
movement, perf-on invocations stay a diagnostic, the schedule is deterministic
and complete, and the validity rules reject a pin that did not hold."""
import json
import random
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))

import limits_analyze as la  # noqa: E402

N_SMALL = 200   # bootstrap replicates in tests


def calls(model, n, seed, noise=0.002, perf_on=False):
    """Synthetic probe rows for one run: model = {t_set, t_run, t_get, gap} in us. With
    the perf flag the driver reports run_duration = t_run - gap."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        j = lambda v: v * (1 + rng.gauss(0, noise))
        t_run = j(model['t_run'])
        out.append({'iteration': i, 't_set_us': j(model['t_set']), 't_get_us': j(model['t_get']),
                    't_run_us': t_run, 'run_duration_us': t_run - model.get('gap', 3.0) if perf_on else None})
    return out


def invocation(p, w, npu, ddr, model, cpu=la.REF_CPU, io='normal', perf='off', variant='main', valid=True, seed=0):
    rows = []
    for run in range(3):
        for r in calls(model, 21, seed * 7 + run, perf_on=perf == 'on'):
            r['run'] = run
            rows.append(r)
    return {'pass': p, 'workload': w, 'npu': npu, 'ddr': ddr, 'cpu': cpu, 'io': io, 'perf': perf,
            'variant': variant, 'id': f'{p}{w}{npu}{ddr}{cpu}{io}{perf}{variant}', 'boot_id': 'boot-a',
            'integrity': {'valid': valid}, 'runs': la.run_medians(rows)}


def t_run(npu, ddr, a, b, c, d=0.0):
    x, y = la.REF_NPU / npu, la.REF_DDR / ddr
    return a + b * x + c * y + d * x * y


def workload_grid(w, a, b, c, d=0.0, t_set=50.0, t_get=30.0, zc_set=None, zc_get=None, cpu_low_run=1.0,
                  cpu_low_dm=1.0, perf_on_scale=1.0):
    """Every invocation a workload has in the registered schedule, both passes."""
    # zlib.crc32, not hash(): str hashes change with PYTHONHASHSEED, which made the
    # synthetic noise, and so test_reversed_dominance_fails, differ per process (#115).
    out, seed = [], zlib.crc32(w.encode()) % 1000
    for p in la.PASSES:
        for npu in la.NPU_MHZ:
            for ddr in la.DDR_MHZ:
                seed += 1
                out.append(invocation(p, w, npu, ddr, {'t_run': t_run(npu, ddr, a, b, c, d), 't_set': t_set,
                                                       't_get': t_get}, seed=seed))
        ref = {'t_run': t_run(950, 2736, a, b, c, d), 't_set': t_set, 't_get': t_get}
        zc = {'t_set': zc_set if zc_set is not None else t_set, 't_get': zc_get if zc_get is not None else t_get}
        out.append(invocation(p, w, 950, 2736, {**ref, 't_run': ref['t_run'] * perf_on_scale}, perf='on',
                              seed=seed + 50))
        out.append(invocation(p, w, 950, 2736, {**ref, **zc}, io='zerocopy', seed=seed + 60))
        out.append(invocation(p, w, 950, la.LOW_DDR, {'t_run': t_run(950, la.LOW_DDR, a, b, c, d), **zc},
                              io='zerocopy', seed=seed + 65))
        out.append(invocation(p, w, 950, 2736, {'t_run': ref['t_run'] * cpu_low_run, 't_set': t_set * cpu_low_dm,
                                                't_get': t_get * cpu_low_dm}, cpu=la.CPU_LOW_MHZ, seed=seed + 70))
    return out


def registered(m1=True, m2=True, m3=True, m4=True):
    """Anchors whose planted behaviour passes (or fails) each manipulation check."""
    inv = []
    inv += workload_grid('compute', a=50, b=2000 if m1 else 20, c=100)
    inv += workload_grid('memory', a=50, b=100, c=1500 if m2 else 10)
    inv += workload_grid('sync', a=150, b=20, c=5)
    inv += workload_grid('datamove', a=200, b=50, c=100, t_set=5000, t_get=4000, cpu_low_dm=2.0 if m3 else 1.05,
                         zc_set=500 if m4 else 6000, zc_get=300 if m4 else 2000)
    return inv


class Fit(unittest.TestCase):
    def test_lstsq_recovers_plane(self):
        pts = [(n, d) for n in la.NPU_MHZ for d in la.DDR_MHZ]
        vals = [t_run(n, d, 10, 200, 300) for n, d in pts]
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
        f = la.workload_fit(idx, 'compute', 't_run', N_SMALL)
        self.assertTrue(f['fitted'])
        self.assertTrue(f['interacting'], f['interaction_share'])

    def test_additive_workload_not_interacting(self):
        idx = la.index(workload_grid('compute', a=50, b=1000, c=100))
        f = la.workload_fit(idx, 'compute', 't_run', N_SMALL)
        self.assertFalse(f['interacting'])
        self.assertAlmostEqual(f['b'], 1000, delta=20)

    def test_incomplete_grid_not_fitted(self):
        inv = [r for r in workload_grid('compute', 50, 1000, 100) if r['npu'] in (950, 700)]
        f = la.workload_fit(la.index(inv), 'compute', 't_run', N_SMALL)
        self.assertFalse(f['fitted'])

    def test_perf_on_rows_never_fitted(self):
        """The grid fit reads perf-off cells only; perf-on rows exist only at the reference."""
        inv = [r for r in workload_grid('compute', 50, 1000, 100) if r['perf'] == 'on']
        f = la.workload_fit(la.index(inv), 'compute', 't_run', N_SMALL)
        self.assertFalse(f['fitted'])
        self.assertEqual(len(f['missing_cells']), len(la.NPU_MHZ) * len(la.DDR_MHZ))


class Shares(unittest.TestCase):
    def test_shares_recover_planted_split(self):
        idx = la.index(workload_grid('resnet50', a=1000, b=6000, c=2000, t_set=300, t_get=200))
        s = la.shares(idx, 'resnet50', N_SMALL)['point']
        total = 1000 + 6000 + 2000 + 500
        self.assertAlmostEqual(s['compute_share'], 6000 / total, delta=0.01)
        self.assertAlmostEqual(s['memory_share'], 2000 / total, delta=0.01)
        self.assertAlmostEqual(s['sync_share'], 1000 / total, delta=0.01)       # the t_run intercept a
        self.assertAlmostEqual(s['data_movement_share'], 500 / total, delta=0.01)
        self.assertAlmostEqual(sum(s[f'{k}_share'] for k in la.SHARE_PARTS), 1.0, places=9)
        self.assertAlmostEqual(s['clock_scaled_share'], 8000 / total, delta=0.01)
        self.assertAlmostEqual(s['clock_scaled_share'] + s['fixed_and_data_movement_share'], 1.0, places=9)

    def test_perf_on_slowdown_does_not_enter_the_shares(self):
        a = la.shares(la.index(workload_grid('resnet50', 1000, 6000, 2000)), 'resnet50', N_SMALL)['point']
        b = la.shares(la.index(workload_grid('resnet50', 1000, 6000, 2000, perf_on_scale=1.3)), 'resnet50',
                      N_SMALL)['point']
        self.assertAlmostEqual(a['compute_share'], b['compute_share'], delta=0.005)

    def test_invalid_invocations_excluded(self):
        inv = workload_grid('resnet50', a=1000, b=6000, c=2000)
        for r in inv:
            if r['npu'] == 950 and r['ddr'] == 2736:
                r['integrity']['valid'] = False
        with self.assertRaises(ValueError):
            la.shares(la.index(inv), 'resnet50', N_SMALL)


class Checks(unittest.TestCase):
    NAMES = ('M1_npu_pin_acts', 'M2_ddr_pin_acts_npu_side', 'M3_cpu_pin_acts_host_side',
             'M4_zerocopy_removes_data_movement')

    def results(self, inv):
        return {k: v['result'] for k, v in la.checks(la.index(inv)).items()}

    def test_all_pass(self):
        self.assertEqual(set(self.results(registered()).values()), {'PASS'})

    def test_each_check_fails_alone(self):
        for i, name in enumerate(self.NAMES):
            flags = [True] * 4
            flags[i] = False
            res = self.results(registered(*flags))
            self.assertEqual(res[name], 'FAIL', (name, res))
            self.assertEqual([v for k, v in res.items() if k != name], ['PASS'] * 3, (name, res))

    def test_checks_read_perf_off_cells(self):
        """Removing every perf-on invocation changes no check."""
        inv = [r for r in registered() if r['perf'] == 'off']
        self.assertEqual(set(self.results(inv).values()), {'PASS'})

    def test_m2_uses_ddr_534(self):
        detail = la.checks(la.index(registered()))['M2_ddr_pin_acts_npu_side']['per_pass']['1']['detail']
        self.assertAlmostEqual(detail['ideal'], 2736 / 534, places=6)

    def test_missing_evidence_fails(self):
        inv = [r for r in registered() if r['workload'] != 'compute']
        self.assertEqual(self.results(inv)['M1_npu_pin_acts'], 'FAIL')


class Localization(unittest.TestCase):
    def split(self, run_ms, host_ms):
        inv = []
        for p in la.PASSES:
            base = {'t_run': 20000, 't_set': 3000, 't_get': 1000}
            slow = {'t_run': 20000 + run_ms * 1000, 't_set': 3000 + host_ms * 1000, 't_get': 1000}
            inv.append(invocation(p, 'resnet50', 950, 1320, slow, seed=p))
            inv.append(invocation(p, 'resnet50', 950, 2736, base, seed=10 + p))
        return la.effect_split(la.index(inv), la.key('resnet50', ddr=1320), la.key('resnet50'), N_SMALL)

    def test_run(self):
        s = self.split(6.5, 0.5)
        self.assertEqual(s['localization'], 'run')
        self.assertAlmostEqual(s['delta_us']['t_run'], 6500, delta=200)

    def test_data_movement(self):
        self.assertEqual(self.split(0.5, 6.5)['localization'], 'data_movement')

    def test_split(self):
        self.assertEqual(self.split(3.5, 3.5)['localization'], 'split')

    def test_no_effect(self):
        self.assertEqual(self.split(0, 0)['localization'], 'no_resolved_effect')


class Report(unittest.TestCase):
    def test_statuses(self):
        inv = registered() + workload_grid('resnet50', a=1000, b=6000, c=2000, d=0)
        inv += workload_grid('kws', a=100, b=400, c=50, d=300)        # interacting
        rep = la.analyze(inv, N_SMALL)
        self.assertEqual(rep['workloads']['resnet50']['status'], 'shares')
        self.assertIsNotNone(rep['workloads']['resnet50']['shares'])
        self.assertTrue(rep['workloads']['kws']['status'].startswith('interacting'))
        self.assertTrue(rep['workloads']['tiny_cnn']['status'].startswith('not fitted'))
        self.assertTrue(rep['question_answered']['answered'])
        self.assertIn('driver-reported', rep['labels']['run_duration'])
        self.assertIn('diagnostic', rep['labels']['driver_gap'])

    def test_m1_fail_means_inseparable(self):
        rep = la.analyze(registered(m1=False) + workload_grid('resnet50', 1000, 6000, 2000), N_SMALL)
        self.assertTrue(rep['workloads']['resnet50']['status'].startswith('inseparable'))
        self.assertNotIn('shares', rep['workloads']['resnet50'])

    def test_perf_flag_is_a_diagnostic(self):
        e = la.analyze(workload_grid('resnet50', 1000, 6000, 2000, perf_on_scale=1.25), N_SMALL)['workloads']
        diag = e['resnet50']['driver_diagnostic']
        self.assertTrue(diag['perf_flag_perturbs'])
        self.assertAlmostEqual(diag['t_run_on_over_off']['ratio'], 1.25, delta=0.01)
        self.assertAlmostEqual(diag['driver_gap_us']['us'], 3.0, delta=0.5)
        self.assertIn('perturbed', diag['label'])
        e = la.analyze(workload_grid('resnet50', 1000, 6000, 2000), N_SMALL)['workloads']
        self.assertFalse(e['resnet50']['driver_diagnostic']['perf_flag_perturbs'])

    def test_cpu_and_zerocopy_sensitivity(self):
        inv = workload_grid('kws', 100, 400, 50, cpu_low_run=1.5, cpu_low_dm=2.0, t_set=100, t_get=100,
                            zc_set=20, zc_get=5)
        s = la.analyze(inv, N_SMALL)['workloads']['kws']['sensitivity']
        self.assertAlmostEqual(s['cpu_1008_over_2208']['t_run']['ratio'], 1.5, delta=0.02)
        self.assertAlmostEqual(s['cpu_1008_over_2208']['data_movement']['ratio'], 2.0, delta=0.02)
        self.assertAlmostEqual(s['zerocopy_over_normal']['data_movement']['ratio'], 0.125, delta=0.01)

    def test_synchronization_is_the_fixed_cost(self):
        rep = la.analyze(registered(), N_SMALL)
        sync = rep['synchronization']
        self.assertAlmostEqual(sync['sync_anchor_t_run_reference']['us'], 150 + 20 + 5, delta=2)
        self.assertAlmostEqual(sync['intercept_a_by_workload']['sync']['a_us'], 150, delta=5)
        lo, hi = sync['intercept_a_by_workload']['sync']['ci']
        self.assertLess(lo, 150 + 5)
        self.assertGreater(hi, 150 - 5)
        npu = sync['sync_anchor_sensitivity']['npu_300_over_950']['t_run']['ratio']
        self.assertAlmostEqual(npu, (150 + 20 * 950 / 300 + 5) / 175, delta=0.01)
        self.assertIn('sync', rep['anchor_purity'])


class Predictions(unittest.TestCase):
    def report(self, small_fixed, large_scaled, c=2000):
        inv = registered()
        inv += workload_grid('tiny_cnn', a=small_fixed, b=40, c=10, t_set=150, t_get=50)
        inv += workload_grid('kws', a=small_fixed, b=40, c=10, t_set=150, t_get=50)
        inv += workload_grid('resnet50', a=800, b=large_scaled, c=c, t_set=2000, t_get=500)
        inv += workload_grid('mnv2_fp16', a=800, b=large_scaled, c=c, t_set=2000, t_get=500)
        return la.analyze(inv, N_SMALL)['predictions']

    def test_registered_hypotheses_hold(self):
        p = self.report(small_fixed=300, large_scaled=20000)
        self.assertEqual({k: v['result'] for k, v in p.items()},
                         {'P1_small_models_fixed_and_data_movement_dominated': 'PASS',
                          'P2_large_models_clock_scaled_dominated': 'PASS',
                          'P3_resnet50_t_run_has_memory_component': 'PASS'})

    def test_reversed_dominance_fails(self):
        inv = registered()
        inv += workload_grid('tiny_cnn', a=5, b=4000, c=10, t_set=5, t_get=5)
        inv += workload_grid('kws', a=5, b=4000, c=10, t_set=5, t_get=5)
        inv += workload_grid('resnet50', a=8000, b=50, c=0, t_set=2000, t_get=500)
        inv += workload_grid('mnv2_fp16', a=8000, b=50, c=0, t_set=2000, t_get=500)
        p = la.analyze(inv, N_SMALL)['predictions']
        self.assertEqual(p['P1_small_models_fixed_and_data_movement_dominated']['result'], 'FAIL')
        self.assertEqual(p['P2_large_models_clock_scaled_dominated']['result'], 'FAIL')
        self.assertNotEqual(p['P3_resnet50_t_run_has_memory_component']['result'], 'PASS')

    def test_missing_workload_not_testable(self):
        p = la.analyze(registered(), N_SMALL)['predictions']
        self.assertEqual(p['P1_small_models_fixed_and_data_movement_dominated']['result'], 'NOT TESTABLE')

    def test_resumed_session_still_answers(self):
        """A session resumed after a reboot pools valid invocations across boots; the boot count is reported."""
        inv = registered()
        inv[0]['boot_id'] = 'boot-b'
        rep = la.analyze(inv, N_SMALL)
        self.assertEqual(rep['question_answered']['boots'], 2)
        self.assertTrue(rep['question_answered']['answered'])
        inv[1]['integrity']['valid'] = False          # e.g. one that spanned a boot
        self.assertFalse(la.analyze(inv, N_SMALL)['question_answered']['answered'])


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
        # grid + perf-on + zero-copy at the reference + zero-copy at the low DDR + A72 1008 + Q2 pair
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

    def test_ddr_534_in_the_default_grid(self):
        self.assertEqual(la.LOW_DDR, 534)
        lines = [line.split() for line in la.schedule(104)]
        self.assertTrue(any(f[3] == '534' and f[6] == 'normal' for f in lines))
        self.assertTrue(any(f[3] == '534' and f[6] == 'zerocopy' for f in lines))

    def test_perf_on_only_at_the_reference(self):
        """Timing invocations run perf off; perf-on ones are the reference-cell diagnostic, one per workload."""
        on = [line.split() for line in la.schedule(104) if line.split()[7] == 'on']
        self.assertEqual(len(on), 2 * len(la.WORKLOADS))
        self.assertEqual({(f[2], f[3], f[4], f[6], f[8]) for f in on}, {('950', '2736', '2208', 'normal', 'main')})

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
                          'scaling_max_freq': '2208000'}, 'soc_temp_mc': 51000, 'boot_id': 'boot-a',
                  'foreign_processes': []}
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
        (d / 'provenance.json').write_text(json.dumps({'git_dirty': dirty, 'corun': False, 'boot_id': 'boot-a',
                                                      'preregistration_blob': None if no_prereg else 'abc123'}))
        return rows, clocks

    def load(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            self.write(Path(t), **kw)
            return la.load_invocation(Path(t), self.LINE)

    def test_valid(self):
        rec = self.load()
        self.assertTrue(rec['integrity']['valid'], rec['integrity'])
        self.assertEqual(rec['runs'][0]['driver_gap'], 120.0)       # t_run - run_duration, a diagnostic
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

    def test_invocation_spanning_a_boot_invalid(self):
        with tempfile.TemporaryDirectory() as t:
            _, clocks = self.write(Path(t))
            post = json.loads(json.dumps(clocks))
            post['boot_id'] = 'boot-b'                      # the board rebooted during the invocation
            self.write(Path(t), post=post)
            rec = la.load_invocation(Path(t), self.LINE)
        self.assertFalse(rec['integrity']['single_boot_invocation'])
        self.assertFalse(rec['integrity']['valid'])

    def test_foreign_process_voids_the_invocation(self):
        with tempfile.TemporaryDirectory() as t:
            _, clocks = self.write(Path(t))
            post = json.loads(json.dumps(clocks))
            post['foreign_processes'] = ['4242 cg-run x']        # another project started during the invocation
            self.write(Path(t), post=post)
            rec = la.load_invocation(Path(t), self.LINE)
        self.assertFalse(rec['integrity']['no_foreign_processes'])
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
