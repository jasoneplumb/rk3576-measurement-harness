"""Issue #104 board tooling (scripts/limits_board.sh) run for real under `sh`.

The board is replaced by a temp directory standing in for the NPU and DMC
devfreq, the A72/A53 cpufreq policies and a thermal zone; stub `sudo` (whose
`tee` also moves cur_freq to a written min, as min = max pinning does on the
board), stub `taskset`, and a stub probe that records the levels it sees. No
hardware is touched. The point is board safety: every path restores the saved
clocks, a cell whose pin does not hold is not run, and a measured run whose
correctness preflight fails is refused.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / 'scripts' / 'limits_board.sh'

FAKE_SUDO = """#!/bin/sh
[ "$1" = -n ] && shift
if [ "$1" = tee ]; then
  f=$2; v=$(cat); printf '%s\\n' "$v" > "$f"
  d=$(dirname "$f")
  if [ -n "$FAKE_STUCK" ] && [ "$(basename "$d")" = "$FAKE_STUCK" ]; then exit 0; fi
  case "$f" in
    */scaling_min_freq) printf '%s\\n' "$v" > "$d/scaling_cur_freq" ;;
    */min_freq) printf '%s\\n' "$v" > "$d/cur_freq" ;;
  esac
  exit 0
fi
exec "$@"
"""
FAKE_PGREP = """#!/bin/sh
# the foreign-process check answers from FAKE_FOREIGN; every other pgrep is the real one
case "$*" in
  *cg-ground*) echo "63 [blkcg_punt_bio]"     # a kernel thread the pattern always matches on the board
               [ -n "$FAKE_FOREIGN" ] && echo "4242 $FAKE_FOREIGN"; exit 0 ;;
esac
exec /usr/bin/pgrep "$@"
"""
FAKE_TASKSET = """#!/bin/sh
shift 2
exec "$@"
"""
FAKE_PROBE = """#!/usr/bin/env python3
import json, os, signal, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
if os.environ.get('FAKE_PROBE_SIGNAL'):
    os.kill(os.getppid(), signal.SIGTERM)
    sys.exit(1)
rd = lambda p: int(open(p).read())
npu, ddr = rd(os.environ['NPU'] + '/cur_freq'), rd(os.environ['DMC'] + '/cur_freq')
cpu = rd(os.environ['POLICY'] + '/scaling_cur_freq')
iters, reps = int(args.get('--iterations', 200)), int(args.get('--repeats', 3))
bad = os.environ.get('FAKE_PROBE_INCORRECT', '') in args.get('--model', '') + ':' + args['--io'] \
      if os.environ.get('FAKE_PROBE_INCORRECT') else False
with open(args['--out'], 'w') as f:
    for run in range(reps):
        for i in range(iters):
            f.write(json.dumps({'run': run, 'iteration': i, 't_set_us': 1.0, 't_run_us': 10.0, 't_get_us': 1.0,
                                'run_duration_us': 5 if args['--perf'] == 'on' else None, 'correct': not bad,
                                'npu_hz_before': npu, 'npu_hz_after': npu, 'ddr_hz_before': ddr,
                                'ddr_hz_after': ddr, 'cpu_khz_before': cpu, 'cpu_khz_after': cpu}) + '\\n')
json.dump({'all_correct': not bad, 'io': args['--io'], 'perf': args['--perf'] == 'on'}, open(args['--meta'], 'w'))
sys.exit(3 if bad else 0)
"""

ORIG = {'npu': {'governor': 'rknpu_ondemand', 'min_freq': '300000000', 'max_freq': '950000000',
                'cur_freq': '950000000'},
        'dmc': {'governor': 'dmc_ondemand', 'min_freq': '534000000', 'max_freq': '2736000000',
                'cur_freq': '1968000000'},
        'policy4': {'scaling_governor': 'ondemand', 'scaling_min_freq': '408000', 'scaling_max_freq': '2208000',
                    'scaling_cur_freq': '1200000'},
        'policy0': {'scaling_governor': 'ondemand', 'scaling_min_freq': '408000', 'scaling_max_freq': '2208000',
                    'scaling_cur_freq': '408000'},
        'thermal': {'type': 'soc-thermal', 'temp': '51000'}}


class LimitsBoardTest(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        for name, files in ORIG.items():
            (self.tmp / name).mkdir()
            for f, v in files.items():
                (self.tmp / name / f).write_text(v + '\n')
        b = self.tmp / 'bin'
        b.mkdir()
        for name, body in (('sudo', FAKE_SUDO), ('taskset', FAKE_TASKSET), ('fake_probe', FAKE_PROBE),
                           ('pgrep', FAKE_PGREP)):
            (b / name).write_text(body)
            (b / name).chmod(0o755)
        self.state = self.tmp / 'state'
        self.env = {**os.environ, 'PATH': f"{b}:{os.environ['PATH']}", 'PY': sys.executable,
                    'NPU': str(self.tmp / 'npu'), 'DMC': str(self.tmp / 'dmc'), 'POLICY': str(self.tmp / 'policy4'),
                    'POLICY0': str(self.tmp / 'policy0'), 'THERMAL': str(self.tmp / 'thermal'),
                    'STATE': str(self.state), 'OUT': str(self.tmp / 'out'), 'PROBE': str(b / 'fake_probe'),
                    'SETTLE': '0'}

    def tearDown(self):
        self._d.cleanup()

    def run_board(self, *args, **env):
        return subprocess.run(['sh', str(BOARD), *args], cwd=ROOT, env={**self.env, **env},
                              capture_output=True, text=True, timeout=300)

    def assert_restored(self):
        for name in ('npu', 'dmc'):
            for f in ('min_freq', 'max_freq'):
                self.assertEqual((self.tmp / name / f).read_text().strip(), ORIG[name][f], (name, f))
        for f in ('scaling_min_freq', 'scaling_max_freq', 'scaling_governor'):
            self.assertEqual((self.tmp / 'policy4' / f).read_text().strip(), ORIG['policy4'][f], f)

    def progress(self):
        return (self.state / 'progress.log').read_text()

    def test_smoke_pins_every_cell_and_restores(self):
        r = self.run_board('smoke')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('SMOKE_DONE', r.stdout)
        self.assertIn('RESTORED npu 300000000-950000000', r.stdout)
        self.assert_restored()
        log = self.progress()
        self.assertNotIn('FAILED', log)
        self.assertNotIn('SKIPPED', log)
        smoke = next(self.state.glob('smoke_*'))
        n300 = [json.loads(line) for line in (smoke / 'smoke_N300_compute' / 'samples.jsonl').read_text().splitlines()]
        self.assertEqual({r['npu_hz_before'] for r in n300}, {300000000})   # the pin was in force during the call
        self.assertEqual({r['run_duration_us'] for r in n300}, {None})       # timing invocations run perf off
        c1008 = json.loads((smoke / 'smoke_C1008_datamove' / 'clocks_pre.json').read_text())
        self.assertEqual(c1008['a72']['scaling_cur_freq'], '1008000')
        perf = json.loads((smoke / 'smoke_ref_resnet50_perf' / 'meta.json').read_text())
        self.assertTrue(perf['perf'])
        pre = json.loads((smoke / 'smoke_D534_memory' / 'clocks_pre.json').read_text())
        self.assertEqual((pre['ddr']['cur_freq'], pre['a72']['scaling_min_freq']), ('534000000', '2208000'))
        self.assertEqual(pre['soc_temp_mc'], 51000)
        self.assertEqual(pre['foreign_processes'], [])                     # the shared-board check ran, clean
        prov = json.loads((smoke / 'smoke_ref_resnet50' / 'provenance.json').read_text())
        self.assertEqual(prov['model_file'], 'artifacts/resnet50_rk3576.rknn')
        self.assertFalse(prov['corun'])

    def test_pin_that_does_not_hold_skips_the_cell_and_restores(self):
        r = self.run_board('smoke', FAKE_STUCK='dmc')    # dmc cur_freq never follows the pin (stays 1968)
        self.assertEqual(r.returncode, 0, r.stderr)
        log = self.progress()
        self.assertIn('pin did not hold', log)
        self.assertIn('INV_SKIPPED smoke_N300_compute', log)
        self.assertNotIn('INV_END', log)
        self.assert_restored()

    def test_signal_mid_run_restores(self):
        r = self.run_board('smoke', FAKE_PROBE_SIGNAL='1')
        self.assertEqual(r.returncode, 130, r.stdout + r.stderr)
        self.assertIn('RESTORED', r.stdout)
        self.assert_restored()

    def test_preflight_passes_and_restores(self):
        r = self.run_board('preflight')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('PREFLIGHT_OK', r.stdout)
        self.assertIn('PREFLIGHT_OK', self.progress())
        pf = next(self.state.glob('preflight_*')) / 'preflight'
        self.assertEqual(len(list(pf.glob('preflight_*_normal'))), 9)
        self.assertEqual(len(list(pf.glob('preflight_*_zerocopy'))), 9)
        pre = json.loads((pf / 'preflight_kws_zerocopy' / 'clocks_pre.json').read_text())
        self.assertEqual((pre['npu']['cur_freq'], pre['ddr']['cur_freq']), ('950000000', '2736000000'))
        self.assert_restored()

    def test_measured_run_refuses_when_a_reference_check_fails(self):
        r = self.run_board('run-all-inner', PATH=self.stub_git(),
                           FAKE_PROBE_INCORRECT='mobilenetv2_rk3576.rknn:normal')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('refusing the measured run', r.stderr)
        self.assertIn('PREFLIGHT_FAILED preflight_mnv2_fp16_normal', self.progress())
        self.assertFalse((self.tmp / 'out' / 'schedule.txt').exists())     # no measured invocation ran
        self.assertIn('RESTORED', r.stdout)
        self.assert_restored()

    def stub_git(self):
        """PATH with a stub git that reports the pre-registration as committed (the container may not see
        the worktree's .git)."""
        g = self.tmp / 'gitbin'
        g.mkdir(exist_ok=True)
        (g / 'git').write_text('#!/bin/sh\n[ "$1" = ls-files ] && exit 0\necho stub\n')
        (g / 'git').chmod(0o755)
        return f"{g}:{self.env['PATH']}"

    def test_resume_runs_only_what_never_ended(self):
        out = self.tmp / 'out'
        out.mkdir()
        lines = [f'1 N950_D2736_C2208 950 2736 2208 kws normal off main {i}' for i in ('a_ok', 'b_failed', 'c_cut')]
        lines.append('1 N500_D534_C2208 500 534 2208 kws normal off main d_new')
        (out / 'schedule.txt').write_text('\n'.join(lines) + '\n')
        (out / 'invocations.log').write_text('INV_END a_ok ok\nINV_END b_failed FAILED (see x)\n')
        (out / 'c_cut').mkdir()                                  # started, cut off by a reboot
        (out / 'c_cut' / 'probe.log').write_text('partial\n')
        r = self.run_board('run-all-inner', RESUME='1', PATH=self.stub_git())
        self.assertEqual(r.returncode, 0, r.stderr)
        log = self.progress()
        self.assertIn('RESUME seed 104', log)
        self.assertIn('PREFLIGHT_OK', log)
        self.assertIn('INV_VOID c_cut', log)
        self.assertEqual(len(list((out / 'void').glob('c_cut.*'))), 1)
        self.assertFalse((out / 'a_ok').exists())               # ended ok: not run again
        self.assertFalse((out / 'b_failed').exists())           # ended FAILED: stays failed, not re-run
        self.assertTrue((out / 'c_cut' / 'samples.jsonl').exists())
        pre = json.loads((out / 'd_new' / 'clocks_pre.json').read_text())
        self.assertEqual((pre['npu']['cur_freq'], pre['ddr']['cur_freq']), ('500000000', '534000000'))
        self.assertIn('boot_id', pre)
        ends = (out / 'invocations.log').read_text().splitlines()
        self.assertEqual(ends[2:], ['INV_END c_cut ok', 'INV_END d_new ok'])
        self.assert_restored()

    def test_measured_run_refuses_while_another_project_runs(self):
        for cmd in ('run-all', 'resume', 'run-all-inner'):
            r = self.run_board(cmd, PATH=self.stub_git(), FAKE_FOREIGN='cg-run /var/tmp/cg-rock4d-x')
            self.assertNotEqual(r.returncode, 0, cmd)
            self.assertIn("another project's processes", r.stderr, cmd)
            self.assertFalse((self.tmp / 'out').exists(), cmd)
        self.assert_restored()

    def test_foreign_process_recorded_in_snapshots(self):
        r = self.run_board('smoke', FAKE_FOREIGN='cg-ground sleep 999')
        self.assertEqual(r.returncode, 0, r.stderr)
        pre = json.loads((next(self.state.glob('smoke_*')) / 'smoke_ref_kws' / 'clocks_pre.json').read_text())
        self.assertEqual(pre['foreign_processes'], ['4242 cg-ground sleep 999'])

    def test_resume_without_a_schedule_refuses(self):
        r = self.run_board('run-all-inner', RESUME='1', PATH=self.stub_git())
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('nothing to resume', r.stderr)

    def test_measured_run_refuses_without_committed_preregistration(self):
        for cmd in ('run-all', 'run-all-inner'):
            r = self.run_board(cmd, PREREG='docs/no-such-preregistration.md')
            self.assertNotEqual(r.returncode, 0, cmd)
            self.assertIn('pre-registration', r.stderr)
            self.assertFalse((self.tmp / 'out').exists(), cmd)

    def test_restore_without_saved_state_is_harmless(self):
        r = self.run_board('restore')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('nothing saved', r.stdout)
        self.assert_restored()

    def test_schedule_matches_the_analyzer(self):
        r = self.run_board('schedule')
        sys.path.insert(0, str(ROOT / 'scripts'))
        import limits_analyze
        self.assertEqual(r.stdout.split('\n')[:-1], limits_analyze.schedule(104))


if __name__ == '__main__':
    unittest.main()
