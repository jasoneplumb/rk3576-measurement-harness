"""Governor-pin session tooling (issue #67, docs/preregistration-governor-pin.md):
the board-side governor command (scripts/governor_pin_board.sh) and the
driver's GOV_CMD extension point (scripts/fnb58_stage6_session.sh).

Both scripts run for real under `sh`. The board is replaced by stub `ssh`,
`sudo` and `journalctl` on PATH and a temp directory standing in for
policy4's sysfs; no hardware is touched.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "scripts" / "governor_pin_board.sh"
DRIVER = ROOT / "scripts" / "fnb58_stage6_session.sh"

FAKE_SUDO = """#!/bin/sh
[ "$1" = -n ] && shift
if [ -n "$FAKE_SUDO_DROP" ] && [ "$1" = tee ]; then cat > /dev/null; exit 0; fi
exec "$@"
"""
FAKE_JOURNALCTL = """#!/bin/sh
echo "journalctl $*"
"""
FAKE_SSH = """#!/bin/sh
for last; do :; done
printf '%s\\n' "$last" >> "$FAKE_SSH_LOG"
if [ -n "$FAKE_SSH_FAIL" ]; then
  case "$last" in *"$FAKE_SSH_FAIL"*) exit 1 ;; esac
fi
exit 0
"""


def fakebin(tmp):
    b = tmp / "bin"
    b.mkdir()
    for name, body in (("sudo", FAKE_SUDO), ("journalctl", FAKE_JOURNALCTL),
                       ("ssh", FAKE_SSH)):
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    return b


class BoardScriptTest(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        self.policy = self.tmp / "policy4"
        self.policy.mkdir()
        (self.policy / "scaling_governor").write_text("ondemand\n")
        self.state = self.tmp / "state"
        self.env = {**os.environ, "PATH": f"{fakebin(self.tmp)}:{os.environ['PATH']}",
                    "GOV_STATE": str(self.state), "POLICY": str(self.policy),
                    "PY": sys.executable}

    def tearDown(self):
        self._d.cleanup()

    def run_board(self, *args, **env):
        return subprocess.run(["sh", str(BOARD), *args], capture_output=True,
                              text=True, env={**self.env, **env})

    def governor(self):
        return (self.policy / "scaling_governor").read_text().strip()

    def govlog(self):
        p = self.state / "governor.jsonl"
        return ([json.loads(x) for x in p.read_text().splitlines()]
                if p.exists() else [])

    def test_sudo_check_is_a_no_op_write(self):
        r = self.run_board("sudo-check")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SUDO_OK policy4 ondemand", r.stdout)
        self.assertEqual(self.governor(), "ondemand")
        self.assertEqual(self.govlog(), [])     # not a step-0 write

    def test_set_refuses_before_save(self):
        r = self.run_board("set", "performance")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("save first", r.stderr)
        self.assertEqual(self.governor(), "ondemand")

    def test_save_refuses_to_overwrite_a_saved_original(self):
        self.assertEqual(self.run_board("save").returncode, 0)
        self.assertEqual(self.run_board("set", "performance").returncode, 0)
        r = self.run_board("save")              # would record "performance"
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(
            (self.state / "orig_policy4_governor").read_text().strip(),
            "ondemand")

    def test_set_writes_reads_back_and_logs(self):
        self.run_board("save")
        r = self.run_board("set", "performance")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.governor(), "performance")
        (rec,) = self.govlog()
        self.assertEqual((rec["requested"], rec["read_back"]),
                         ("performance", "performance"))
        self.assertIsInstance(rec["monotonic_s"], float)
        self.assertRegex(rec["utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")

    def test_read_back_mismatch_fails_and_is_logged(self):
        self.run_board("save")
        r = self.run_board("set", "performance", FAKE_SUDO_DROP="1")
        self.assertNotEqual(r.returncode, 0)
        (rec,) = self.govlog()
        self.assertEqual((rec["requested"], rec["read_back"]),
                         ("performance", "ondemand"))

    def test_only_the_two_registered_governors(self):
        self.run_board("save")
        for g in ("userspace", "powersave", ""):
            self.assertNotEqual(self.run_board("set", g).returncode, 0, g)
        self.assertEqual(self.governor(), "ondemand")

    def test_restore_writes_back_logs_and_archives(self):
        self.run_board("save")
        self.run_board("set", "performance")
        r = self.run_board("restore")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("RESTORED policy4 ondemand", r.stdout)
        self.assertEqual(self.governor(), "ondemand")
        self.assertEqual(self.govlog()[-1]["requested"], "ondemand")
        self.assertFalse((self.state / "orig_policy4_governor").exists())
        self.assertEqual(len(list(self.state.glob(
            "orig_policy4_governor.restored.*"))), 1)
        # Archived, so the next session can save again.
        self.assertEqual(self.run_board("save").returncode, 0)

    def test_failed_restore_keeps_the_saved_original(self):
        self.run_board("save")
        self.run_board("set", "performance")
        r = self.run_board("restore", FAKE_SUDO_DROP="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue((self.state / "orig_policy4_governor").exists())

    def test_restore_with_nothing_saved_is_harmless(self):
        r = self.run_board("restore")
        self.assertEqual(r.returncode, 0)
        self.assertIn("nothing saved", r.stdout)

    def test_journal_reads_sshd_between_two_times(self):
        r = self.run_board("journal", "2026-11-02 10:00", "2026-11-02 12:00")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("-u ssh --since 2026-11-02 10:00 --until 2026-11-02 12:00",
                      r.stdout)
        self.assertNotEqual(self.run_board("journal", "x").returncode, 0)


GOV_CMD = "GOV_STATE=s scripts/governor_pin_board.sh"


class DriverTest(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        (self.tmp / "scripts").mkdir()
        # The offset probe runs host-side; a stub that succeeds is enough here.
        (self.tmp / "scripts" / "host_board_clock_offset.py").write_text("")
        self.sshlog = self.tmp / "ssh.log"
        self.env = {**os.environ,
                    "PATH": f"{fakebin(self.tmp)}:{os.environ['PATH']}",
                    "FAKE_SSH_LOG": str(self.sshlog), "BOARD": "fake",
                    "EVID": "ev", "SETTLE_S": "0", "WINDOW_S": "0",
                    "GAP_S": "0"}

    def tearDown(self):
        self._d.cleanup()

    def drive(self, *args, **env):
        r = subprocess.run(["sh", str(DRIVER), *args], capture_output=True,
                           text=True, cwd=self.tmp, env={**self.env, **env})
        calls = ([c.split(" && ", 1)[1] for c in
                  self.sshlog.read_text().splitlines()]
                 if self.sshlog.exists() else [])
        return r, calls

    def test_unset_reproduces_the_two_field_path(self):
        r, calls = self.drive("run", "b1_w1:A0", TAG_PREFIX="drift_",
                              MARK_CMD="mark")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(calls, [
            " scripts/kws_stage6_energy_board.sh arm-start b1_w1 A0",
            "mark drift_b1_w1_A0_start", "mark drift_b1_w1_A0_end",
            " scripts/kws_stage6_energy_board.sh arm-wait b1_w1 A0"])

    def test_three_field_spec_threads_arm_and_condition(self):
        r, calls = self.drive("run", "b1_w1:A0:OD", "b1_w2:A0:PF",
                              GOV_CMD=GOV_CMD, TAG_PREFIX="gov_",
                              MARK_CMD="mark")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(calls, [
            f"{GOV_CMD} sudo-check", f"{GOV_CMD} save",
            f"{GOV_CMD} set ondemand",
            " scripts/kws_stage6_energy_board.sh arm-start b1_w1 A0",
            "mark gov_b1_w1_OD_start", "mark gov_b1_w1_OD_end",
            " scripts/kws_stage6_energy_board.sh arm-wait b1_w1 A0",
            f"{GOV_CMD} set performance",
            " scripts/kws_stage6_energy_board.sh arm-start b1_w2 A0",
            "mark gov_b1_w2_PF_start", "mark gov_b1_w2_PF_end",
            " scripts/kws_stage6_energy_board.sh arm-wait b1_w2 A0",
            f"{GOV_CMD} restore"])
        self.assertIn("GOVERNOR_RESTORED", r.stdout)

    def test_od_after_od_still_writes(self):
        _, calls = self.drive("run", "b2_w2:A0:OD", "b2_w3:A0:OD",
                              GOV_CMD=GOV_CMD)
        self.assertEqual(calls.count(f"{GOV_CMD} set ondemand"), 2)

    def test_bad_specs_are_refused_before_any_board_contact(self):
        for bad in ("b1_w1:A0", "b1_w1:A0:XX", "b1_w1:A0:OD:x", "b1_w1::OD",
                    ":A0:OD", "b1_w1:A0:"):
            r, calls = self.drive("run", "b1_w1:A0:OD", bad, GOV_CMD=GOV_CMD)
            self.assertEqual(r.returncode, 2, bad)
            self.assertEqual(calls, [], bad)
            self.assertNotIn("SESSION_START", r.stdout, bad)
            self.sshlog.unlink(missing_ok=True)

    def test_failed_set_aborts_before_launch_and_session_continues(self):
        r, calls = self.drive("run", "b1_w1:A0:PF", "b1_w2:A0:OD",
                              GOV_CMD=GOV_CMD, TAG_PREFIX="gov_",
                              FAKE_SSH_FAIL="set performance")
        self.assertIn("WINDOW_ABORT gov_b1_w1_PF: governor set failed", r.stdout)
        self.assertNotIn(
            " scripts/kws_stage6_energy_board.sh arm-start b1_w1 A0", calls)
        self.assertIn(
            " scripts/kws_stage6_energy_board.sh arm-start b1_w2 A0", calls)
        self.assertEqual(calls[-1], f"{GOV_CMD} restore")

    def test_failed_save_aborts_the_session_and_still_restores(self):
        r, calls = self.drive("run", "b1_w1:A0:OD", GOV_CMD=GOV_CMD,
                              FAKE_SSH_FAIL=" save")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SESSION_ABORT: save failed", r.stdout)
        self.assertNotIn(f"{GOV_CMD} set ondemand", calls)
        self.assertEqual(calls[-1], f"{GOV_CMD} restore")

    def test_failed_restore_is_shouted(self):
        r, _ = self.drive("run", "b1_w1:A0:OD", GOV_CMD=GOV_CMD,
                          FAKE_SSH_FAIL=" restore")
        self.assertIn("GOVERNOR_RESTORE_FAILED", r.stdout)

    def test_one_with_condition(self):
        r, calls = self.drive("one", "b3_w1", "A0", "OD", GOV_CMD=GOV_CMD,
                              TAG_PREFIX="gov_", MARK_CMD="mark")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("mark gov_b3_w1_OD_start", calls)
        self.assertEqual(calls[-1], f"{GOV_CMD} restore")
        r, calls = self.drive("one", "b3_w1", "A0", GOV_CMD=GOV_CMD)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
