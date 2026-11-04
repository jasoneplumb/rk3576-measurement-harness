"""Power-path session tooling (issue #67, docs/preregistration-power-path.md):
the extended mark writer (scripts/power_path_mark.py), the both-policy pin
command (scripts/cpu_pin_board.sh) and the driver's PIN_CMD hook
(scripts/fnb58_stage6_session.sh) — plus the writer->analyzer contract: two
real marks from the writer feed scripts/power_path_analyze.py's own checks.

No hardware: a fake filesystem root stands in for /sys and /proc, and stub
ssh / sudo / journalctl stand in for the board.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import power_path_analyze as ppa
import power_path_mark as ppm
import residency
from test_drift_mark import fake_root, put
from test_governor_pin_tooling import fakebin

BOARD = ROOT / "scripts" / "cpu_pin_board.sh"
DRIVER = ROOT / "scripts" / "fnb58_stage6_session.sh"


def power_path_root(root, gov="performance", usb_active=1000, a53_max=300):
    """#72's fake root plus policy0, regulators, USB runtime PM and Wi-Fi PM."""
    fake_root(root)
    for pol, mx, cpus in (("policy4", "2208000", "4 5 6 7"),
                          ("policy0", "2016000", "0 1 2 3")):
        d = f"sys/devices/system/cpu/cpufreq/{pol}"
        put(root, f"{d}/scaling_governor", f"{gov}\n")
        put(root, f"{d}/scaling_cur_freq", f"{mx}\n")
        put(root, f"{d}/affected_cpus", f"{cpus}\n")
        put(root, f"{d}/related_cpus", f"{cpus}\n")
        put(root, f"{d}/stats/time_in_state",
            f"408000 50\n{mx} {a53_max if pol == 'policy0' else 300}\n")
        put(root, f"{d}/stats/total_trans", "10\n")
    for i, (name, uv) in enumerate((("vdd_cpu_big_s0", 887500),
                                    ("vcc5v0_host", 5000000),
                                    ("vcc5v0_host", 5000000))):
        r = f"sys/class/regulator/regulator.{i}"
        put(root, f"{r}/name", f"{name}\n")
        put(root, f"{r}/state", "enabled\n")
        put(root, f"{r}/microvolts", f"{uv}\n")
        put(root, f"{r}/num_users", "1\n")
    put(root, "sys/class/regulator/regulator.0/opmode", "normal\n")
    for dev, act in (("3-1.4", usb_active), ("usb2", 500)):
        p = f"sys/bus/usb/devices/{dev}/power"
        put(root, f"{p}/control", "on\n" if dev == "3-1.4" else "auto\n")
        put(root, f"{p}/runtime_status", "active\n")
        put(root, f"{p}/runtime_active_time", f"{act}\n")
        put(root, f"{p}/runtime_suspended_time", "0\n")
    # A USB interface: a power/ dir with no counters must be left out.
    put(root, "sys/bus/usb/devices/3-1.4:1.0/power/runtime_status",
        "suspended\n")
    put(root, "sys/class/net/wlan0/device/power/control", "on\n")
    put(root, "sys/class/net/wlan0/device/power/runtime_status", "active\n")


class MarkTest(unittest.TestCase):
    def test_record_extends_the_drift_mark(self):
        with tempfile.TemporaryDirectory() as d:
            power_path_root(d)
            r = ppm.mark("x", d)
            for k in ("utc", "monotonic_s", "cpufreq", "thermal_mc", "net",
                      "residency"):            # #67's mark, unchanged
                self.assertIn(k, r)
            self.assertEqual(r["regulators"]["vdd_cpu_big_s0"],
                             {"state": "enabled", "microvolts": 887500,
                              "opmode": "normal", "num_users": 1})
            # A repeated name is kept, not overwritten.
            self.assertIn("vcc5v0_host@regulator.2", r["regulators"])
            self.assertEqual(sorted(r["usb"]), ["3-1.4", "usb2"])
            self.assertEqual(r["usb"]["3-1.4"]["control"], "on")
            self.assertEqual(r["wifi_pm"], {"control": "on",
                                            "runtime_status": "active"})

    def test_snapshot_s_covers_the_extension(self):
        with tempfile.TemporaryDirectory() as d:
            power_path_root(d)
            r = ppm.mark("x", d)
            self.assertGreaterEqual(r["snapshot_s"], 0.0)
            self.assertLess(r["snapshot_s"], 5.0)

    def test_cli_appends_and_summarizes(self):
        with tempfile.TemporaryDirectory() as d:
            power_path_root(d)
            out = Path(d) / "m.jsonl"
            for label in ("a", "b"):
                p = subprocess.run([sys.executable, str(ROOT / "scripts" /
                                    "power_path_mark.py"), "--out", str(out),
                                    "--root", d, label], capture_output=True,
                                   text=True, check=True)
            self.assertEqual(len(out.read_text().splitlines()), 2)
            s = json.loads(p.stdout)
            self.assertEqual(s["governors"], {"policy0": "performance",
                                              "policy4": "performance"})
            self.assertEqual((s["regulators"], s["usb"]), (3, 2))


class ContractTest(unittest.TestCase):
    """Two real marks from the writer feed the registered analyzer."""

    def test_writer_output_satisfies_the_analyzer(self):
        with tempfile.TemporaryDirectory() as d:
            power_path_root(d, usb_active=1000, a53_max=300)
            a = ppm.mark("s", d)
            power_path_root(d, usb_active=241000, a53_max=600)
            b = ppm.mark("e", d)
        held, _ = ppa.pin_held(a, b)
        self.assertTrue(held)
        self.assertTrue(ppa.path_complete(a, b))
        cov = ppa.path_covariates(a, b)
        self.assertEqual(cov["regulator_events"], 0)
        self.assertEqual(cov["reg:vdd_cpu_big_s0:uV"], 887500)
        self.assertEqual(cov["usb:3-1.4:active_share"], 1.0)
        shares = ppa.pin_shares(residency.delta(a["residency"], b["residency"]))
        self.assertEqual(shares, {"policy4": None, "policy0": 1.0})
        # policy4's counter did not move in this fixture, so its share is
        # undefined, not 1.0: the analyzer must see None, never a guess.

    def test_unpinned_policy_fails_the_eleventh_check(self):
        with tempfile.TemporaryDirectory() as d:
            power_path_root(d, gov="ondemand")
            a = b = ppm.mark("s", d)
        self.assertFalse(ppa.pin_held(a, b)[0])


class BoardScriptTest(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        self.cf = self.tmp / "cpufreq"
        for p in ("policy0", "policy4"):
            put(self.cf, f"{p}/scaling_governor", "ondemand\n")
            put(self.cf, f"{p}/ondemand/up_threshold", "25\n")
            put(self.cf, f"{p}/ondemand/sampling_rate", "200000\n")
        self.state = self.tmp / "state"
        self.env = {**os.environ,
                    "PATH": f"{fakebin(self.tmp)}:{os.environ['PATH']}",
                    "PIN_STATE": str(self.state), "CPUFREQ": str(self.cf),
                    "PY": sys.executable}

    def tearDown(self):
        self._d.cleanup()

    def run_board(self, *args, **env):
        return subprocess.run(["sh", str(BOARD), *args], capture_output=True,
                              text=True, env={**self.env, **env})

    def gov(self, p):
        return (self.cf / p / "scaling_governor").read_text().strip()

    def tun(self, p, t):
        return (self.cf / p / "ondemand" / t).read_text().strip()

    def test_sudo_check_touches_both_policies_without_change(self):
        r = self.run_board("sudo-check")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("policy0=ondemand policy4=ondemand", r.stdout)

    def test_set_refused_before_save_and_save_refuses_twice(self):
        self.assertNotEqual(self.run_board("set", "performance").returncode, 0)
        self.assertEqual(self.run_board("save").returncode, 0)
        self.assertNotEqual(self.run_board("save").returncode, 0)

    def test_set_pins_both_and_logs_each(self):
        self.run_board("save")
        r = self.run_board("set", "performance")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.gov("policy0"), self.gov("policy4")),
                         ("performance", "performance"))
        log = [json.loads(x) for x in
               (self.state / "pin.jsonl").read_text().splitlines()]
        self.assertEqual([(x["policy"], x["read_back"]) for x in log],
                         [("policy0", "performance"),
                          ("policy4", "performance")])

    def test_restore_brings_back_governors_and_tunables(self):
        self.run_board("save")
        self.run_board("set", "performance")
        # What the kernel does on a governor write: tunables reset.
        for p in ("policy0", "policy4"):
            put(self.cf, f"{p}/ondemand/up_threshold", "95\n")
            put(self.cf, f"{p}/ondemand/sampling_rate", "10000\n")
        r = self.run_board("restore")
        self.assertEqual(r.returncode, 0, r.stderr)
        for p in ("policy0", "policy4"):
            self.assertEqual(self.gov(p), "ondemand")
            self.assertEqual(self.tun(p, "up_threshold"), "25")
            self.assertEqual(self.tun(p, "sampling_rate"), "200000")
        self.assertFalse((self.state / "orig").exists())
        self.assertEqual(len(list(self.state.glob("orig.restored.*"))), 1)

    def test_failed_restore_keeps_the_originals(self):
        self.run_board("save")
        self.run_board("set", "performance")
        r = self.run_board("restore", FAKE_SUDO_DROP="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertTrue((self.state / "orig").exists())

    def test_only_registered_governors(self):
        self.run_board("save")
        self.assertNotEqual(self.run_board("set", "userspace").returncode, 0)


class DriverTest(unittest.TestCase):
    PIN = "PIN_STATE=s scripts/cpu_pin_board.sh"
    STAGE = " scripts/kws_stage6_energy_board.sh"

    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.tmp = Path(self._d.name)
        (self.tmp / "scripts").mkdir()
        (self.tmp / "scripts" / "host_board_clock_offset.py").write_text("")
        self.sshlog = self.tmp / "ssh.log"
        self.env = {**os.environ,
                    "PATH": f"{fakebin(self.tmp)}:{os.environ['PATH']}",
                    "FAKE_SSH_LOG": str(self.sshlog), "BOARD": "fake",
                    "EVID": "ev", "SETTLE_S": "0", "WINDOW_S": "0",
                    "GAP_S": "0", "TAG_PREFIX": "path_", "MARK_CMD": "mark"}

    def tearDown(self):
        self._d.cleanup()

    def drive(self, *args, **env):
        r = subprocess.run(["sh", str(DRIVER), *args], capture_output=True,
                           text=True, cwd=self.tmp, env={**self.env, **env})
        calls = ([c.split(" && ", 1)[1] for c in
                  self.sshlog.read_text().splitlines()]
                 if self.sshlog.exists() else [])
        return r, calls

    def test_pin_once_then_windows_then_restore(self):
        r, calls = self.drive("run", "b1_w1:A0", "b1_w2:C1000",
                              PIN_CMD=self.PIN)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(calls, [
            f"{self.PIN} sudo-check", f"{self.PIN} save",
            f"{self.PIN} set performance",
            f"{self.STAGE} arm-start b1_w1 A0",
            "mark path_b1_w1_A0_start", "mark path_b1_w1_A0_end",
            f"{self.STAGE} arm-wait b1_w1 A0",
            f"{self.STAGE} arm-start b1_w2 C1000",
            "mark path_b1_w2_C1000_start", "mark path_b1_w2_C1000_end",
            f"{self.STAGE} arm-wait b1_w2 C1000",
            f"{self.PIN} restore"])
        self.assertIn("PIN_RESTORED", r.stdout)

    def test_failed_pin_aborts_before_any_window_and_restores(self):
        r, calls = self.drive("run", "b1_w1:A0", PIN_CMD=self.PIN,
                              FAKE_SSH_FAIL="set performance")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SESSION_ABORT: pin set failed", r.stdout)
        self.assertNotIn("SESSION_START", r.stdout)
        self.assertFalse(any("arm-start" in c for c in calls))
        self.assertEqual(calls[-1], f"{self.PIN} restore")

    def test_gov_and_pin_together_are_refused_with_no_board_contact(self):
        r, calls = self.drive("run", "b1_w1:A0:OD", PIN_CMD=self.PIN,
                              GOV_CMD="GOV_STATE=g scripts/governor_pin_board.sh")
        self.assertEqual(r.returncode, 2)
        self.assertEqual(calls, [])

    def test_unset_is_unchanged(self):
        r, calls = self.drive("run", "b1_w1:A0", TAG_PREFIX="drift_")
        self.assertEqual(calls, [f"{self.STAGE} arm-start b1_w1 A0",
                                 "mark drift_b1_w1_A0_start",
                                 "mark drift_b1_w1_A0_end",
                                 f"{self.STAGE} arm-wait b1_w1 A0"])

    def test_one_with_pin(self):
        r, calls = self.drive("one", "b3_w2", "C1000", PIN_CMD=self.PIN)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(calls[2], f"{self.PIN} set performance")
        self.assertIn("mark path_b3_w2_C1000_start", calls)
        self.assertEqual(calls[-1], f"{self.PIN} restore")


if __name__ == "__main__":
    unittest.main()
