"""Power-path session analysis (issue #67, docs/preregistration-power-path.md):
the twelfth-check additions, both-policy pin shares, power-path covariates,
the nomination rule, P1-P7 and path_verdict, plus each interpretation the
analyzer header fixes before any window.

Synthetic files only. The window path runs #67's frozen window() and the real
residency.delta() / drift_correlate.covariates().
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import fnb58_energy_analyze as fea
import power_path_analyze as ppa
from test_drift_session_analyze import (BASE_UTC, NET_END, NET_START, NS,
                                        _utc, mark, snapshot, write_log)

REGS = {"vdd_cpu_big_s0": {"state": "enabled", "microvolts": 887500,
                           "opmode": "normal", "num_users": 1},
        "vcc5v0_host": {"state": "enabled", "microvolts": 5000000,
                        "opmode": None, "num_users": 2}}


def usb(active, suspended):
    return {"3-1.4": {"control": "on", "runtime_status": "active",
                      "active_ms": active, "suspended_ms": 0},
            "usb2": {"control": "auto", "runtime_status": "suspended",
                     "active_ms": 500, "suspended_ms": suspended}}


def pinned_snapshot(mono_ns, a72_max, a53_max, a72_low=50, a53_low=50):
    s = snapshot(mono_ns)
    s["cpufreq"]["policy4"]["time_in_state"] = {"408000": a72_low,
                                                "2208000": a72_max}
    s["cpufreq"]["policy0"]["time_in_state"] = {"408000": a53_low,
                                                "2016000": a53_max}
    return s


def cpufreq(gov4, gov0):
    return {"policy4": {"cur_khz": "2208000", "governor": gov4, "cpus": "4-7"},
            "policy0": {"cur_khz": "2016000", "governor": gov0, "cpus": "0-3"}}


class WindowTest(unittest.TestCase):
    def make(self, tmp, gov0_end="performance", end_usb=True, a53_low_end=50,
             end_regs=None):
        base = fea.utc_ns(BASE_UTC)
        launch, t0, t1 = 1000.0, 1045.0, 1285.0
        log = tmp / "log.jsonl"
        write_log(log, [(base + int((40.0 + 0.1 * i) * NS) - int(0.2 * NS),
                         5.0, 3.3 / 5.0, True) for i in range(2500)])
        s0 = pinned_snapshot(int(t0 * NS), 100, 100)
        s1 = pinned_snapshot(int(t1 * NS), 300, 300, a53_low=a53_low_end)
        m0 = mark("p_start", _utc(base, 45.0), t0, s0, net=NET_START)
        m1 = mark("p_end", _utc(base, 285.0), t1, s1,
                  thermal={"soc-thermal": 50400, "bigcore0": 52600},
                  net=NET_END)
        m0["cpufreq"] = cpufreq("performance", "performance")
        m1["cpufreq"] = cpufreq("performance", gov0_end)
        m0["regulators"], m0["usb"] = REGS, usb(1000, 100000)
        m1["regulators"] = REGS if end_regs is None else end_regs
        m1["usb"] = usb(241000, 340000) if end_usb else {}
        marks = tmp / "marks.jsonl"
        marks.write_text(json.dumps(m0) + "\n" + json.dumps(m1) + "\n")
        offsets = tmp / "offsets.json"
        offsets.write_text(json.dumps(
            [{"offset_s": 0.2, "uncertainty_s": 0.14}] * 2))
        bracket = tmp / "live_run.json"
        bracket.write_text(json.dumps({"monotonic_span_ns": [
            int((launch + 10) * NS), int((launch + 360) * NS)]}))
        out = tmp / "w.json"
        ppa.window(type("A", (), {
            "log": str(log), "marks": str(marks), "offsets": str(offsets),
            "start_mark": "p_start", "end_mark": "p_end", "block": 1,
            "position": 1, "arm": "A0", "bracket": [str(bracket)],
            "out": str(out)}))
        return json.loads(out.read_text())

    def test_valid_window_with_both_pin_shares_and_covariates(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d))
            self.assertTrue(w["integrity"]["valid"], w["integrity"])
            self.assertEqual(w["pin_shares"], {"policy4": 1.0, "policy0": 1.0})
            c = w["path_covariates"]
            self.assertEqual(c["regulator_events"], 0)
            self.assertEqual(c["reg:vdd_cpu_big_s0:uV"], 887500)
            self.assertEqual(c["usb:3-1.4:active_share"], 1.0)
            # usb2: active 0 of 240,000 ms in-window -> share 0.0
            self.assertEqual(c["usb:usb2:active_share"], 0.0)

    def test_a53_share_below_max_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), a53_low_end=250)   # 200 low, 200 max
            self.assertAlmostEqual(w["pin_shares"]["policy0"], 0.5)

    def test_a53_not_pinned_at_a_mark_invalidates(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), gov0_end="ondemand")
            self.assertFalse(w["integrity"]["pin_held"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertTrue(w["integrity"]["coverage_ok"])

    def test_missing_usb_table_fails_the_twelfth_check(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), end_usb=False)
            self.assertFalse(w["integrity"]["power_path_complete"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertIsNone(w["path_covariates"])

    def test_regulator_set_differing_between_marks_fails(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), end_regs={"vdd_cpu_big_s0":
                                             REGS["vdd_cpu_big_s0"]})
            self.assertFalse(w["integrity"]["power_path_complete"])

    def test_unknown_arm_refused(self):
        with self.assertRaises(SystemExit):
            ppa.window(type("A", (), {"arm": "I0"}))


class CovariateTest(unittest.TestCase):
    def test_regulator_events_count_any_field_change_once(self):
        a = {"regulators": {"r1": {"state": "enabled", "microvolts": 1,
                                   "opmode": "normal"},
                            "r2": {"state": "enabled", "microvolts": 1,
                                   "opmode": "normal"}},
             "usb": {}}
        b = json.loads(json.dumps(a))
        b["regulators"]["r1"]["microvolts"] = 2
        b["regulators"]["r1"]["opmode"] = "idle"     # same regulator: once
        b["regulators"]["r2"]["state"] = "disabled"
        self.assertEqual(ppa.path_covariates(a, b)["regulator_events"], 2)

    def test_zero_denominator_usb_share_is_absent(self):
        a = {"regulators": {}, "usb": {"d": {"active_ms": 5, "suspended_ms": 5}}}
        self.assertNotIn("usb:d:active_share", ppa.path_covariates(a, a))


def win(block, pos, arm, power, valid=True, cov=None, shares=(1.0, 1.0),
        ddr=1.0):
    return {"block": block, "position": pos, "arm": arm,
            "mean_power_w": power, "u_w": 0.004, "v_ge_frac": 1.0,
            "mark_snapshot_s": [0.1, 0.1],
            "pin_shares": {"policy4": shares[0], "policy0": shares[1]},
            "path_covariates": cov if cov is not None else {"regulator_events": 0},
            "ddr_top_share": ddr, "net": {"rx_bytes": 6000, "tx_bytes": 6000},
            "thermal_mean_c": 55.0, "integrity": {"valid": valid}}


WANDER = [0.067, 0.043, 0.007, 0.020, 0.121, 0.026]
STABLE = [0.005, 0.010, 0.003, 0.008, 0.012, 0.006]


def session(a0_diffs, c_diffs, a0_base=3.30, c_base=3.26, cov_fn=None):
    ws = []
    for i, (da, dc_) in enumerate(zip(a0_diffs, c_diffs)):
        b = i + 1
        powers = {"A0": (a0_base, a0_base + da), "C1000": (c_base, c_base + dc_)}
        for a in ("A0", "C1000"):
            (p1, p2), _ = ppa.pair_positions(b, a)
            for p, pw in ((p1, powers[a][0]), (p2, powers[a][1])):
                cov = cov_fn(a, pw) if cov_fn else None
                ws.append(win(b, p, a, pw, cov=cov))
    return ws


def run_report(windows):
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, w in enumerate(windows):
            p = Path(d) / f"w{i}.json"
            p.write_text(json.dumps(w))
            paths.append(str(p))
        out = Path(d) / "r.json"
        ppa.report(type("A", (), {"windows": paths, "out": str(out)}))
        return json.loads(out.read_text())


def tracking(arm, power):
    """A USB share that tracks A0's power exactly; constant in C1000."""
    return {"regulator_events": 0, "reg:vdd_cpu_big_s0:uV": 887500,
            "usb:3-1.4:active_share": power if arm == "A0" else 1.0}


class ReportTest(unittest.TestCase):
    def test_orientation(self):
        self.assertEqual(ppa.schedule(1), ("A0", "C1000", "C1000", "A0"))
        self.assertEqual(ppa.schedule(2), ("C1000", "A0", "A0", "C1000"))
        self.assertEqual(ppa.pair_positions(2, "A0"), ((2, 3), "adjacent"))

    def test_nominated(self):
        r = run_report(session(WANDER, STABLE, cov_fn=tracking))
        self.assertEqual(r["path_verdict"], "nominated")
        self.assertEqual(r["nominations"]["nominated"],
                         ["usb:3-1.4:active_share"])
        t = r["nominations"]["table"]
        self.assertEqual(t["reg:vdd_cpu_big_s0:uV"]["status"], "constant")
        self.assertEqual(t["regulator_events"]["status"], "constant")
        # Only the one non-constant covariate was compared.
        self.assertEqual(r["nominations"]["comparisons_made"], 1)
        self.assertEqual(r["predictions"]["P5_c1000_repeats_pinned"], "PASS")

    def test_none_nominated(self):
        r = run_report(session(WANDER, STABLE))
        self.assertEqual(r["path_verdict"], "none_nominated")
        self.assertEqual(r["predictions"]["P6_path_covariate_nominated"],
                         "FAIL")

    def test_weak_association_is_not_nominated(self):
        # A covariate with distinct values but no tie to power.
        def noise(arm, power):
            return {"usb:x:active_share":
                    {3.30: 0.5, 3.367: 0.2, 3.343: 0.9, 3.307: 0.1,
                     3.32: 0.7, 3.421: 0.4, 3.326: 0.3}.get(round(power, 3), 0.6)}
        r = run_report(session(WANDER, STABLE, cov_fn=noise))
        row = r["nominations"]["table"]["usb:x:active_share"]
        self.assertLess(abs(row["A0"]["spearman"]), ppa.P6_RHO_MIN)
        self.assertEqual(row["status"], "not_nominated")

    def test_covariate_missing_in_one_a0_window_is_incomplete(self):
        ws = session(WANDER, STABLE, cov_fn=tracking)
        a0 = next(w for w in ws if w["arm"] == "A0")
        del a0["path_covariates"]["usb:3-1.4:active_share"]
        r = run_report(ws)
        t = r["nominations"]["table"]["usb:3-1.4:active_share"]
        self.assertEqual(t["status"], "incomplete")
        self.assertEqual(r["path_verdict"], "none_nominated")

    def test_no_wander_is_inconclusive(self):
        r = run_report(session(STABLE, STABLE, cov_fn=tracking))
        self.assertEqual(r["path_verdict"], "inconclusive_no_wander")

    def test_pin_failure_takes_precedence(self):
        ws = session(WANDER, STABLE, cov_fn=tracking)
        ws[3]["pin_shares"]["policy0"] = 0.99
        r = run_report(ws)
        self.assertEqual(r["predictions"]["P3_pin_holds"], "FAIL")
        self.assertEqual(r["path_verdict"], "inconclusive_pin_failed")

    def test_missing_pin_share_fails_p3_flagged(self):
        ws = session(WANDER, STABLE)
        ws[0]["pin_shares"]["policy4"] = None
        r = run_report(ws)
        self.assertEqual(r["predictions"]["P3_pin_holds"], "FAIL")
        self.assertTrue(r["prediction_detail"]["P3_evidence_missing"])

    def test_c1000_wandering_fails_p5_without_changing_path_verdict(self):
        r = run_report(session(WANDER, WANDER, cov_fn=tracking))
        self.assertEqual(r["predictions"]["P5_c1000_repeats_pinned"], "FAIL")
        self.assertEqual(r["path_verdict"], "nominated")

    def test_fewer_than_three_blocks(self):
        r = run_report(session(WANDER[:2], STABLE[:2], cov_fn=tracking))
        self.assertEqual(r["path_verdict"], "not_resolved")

    def test_wrong_orientation_and_duplicates_invalidate_blocks(self):
        ws = session(WANDER, STABLE)
        for w in ws:
            if w["block"] == 2:
                w["arm"] = ppa.schedule(1)[w["position"] - 1]
        ws.append(dict(ws[0]))
        r = run_report(ws)
        self.assertFalse(r["blocks"]["2"]["schedule_ok"])
        self.assertEqual(r["blocks"]["1"]["duplicate_positions"], [1])
        self.assertEqual(r["resolution"]["n_blocks"], 4)

    def test_p7_judges_valid_windows_outside_valid_blocks(self):
        # Interpretation 1.
        ws = session(WANDER, STABLE)
        ws[0]["integrity"]["valid"] = False
        ws[1]["ddr_top_share"] = 0.99
        r = run_report(ws)
        self.assertFalse(r["blocks"]["1"]["valid"])
        self.assertEqual(r["predictions"]["P7_ddr_wifi_quiet"], "FAIL")

    def test_d_b_sign_and_floor(self):
        r = run_report(session(WANDER, STABLE, cov_fn=tracking))
        res = r["resolution"]
        self.assertGreater(res["mean_d_b_w"], 0)     # A0 base above C1000
        self.assertAlmostEqual(res["u_block_w"], 0.121)
        self.assertEqual(res["floor_w"], max(res["budget_w"],
                                             res["scatter_term_w"],
                                             res["u_block_w"]))
        self.assertEqual(r["standing_floor_w"], 0.0273)

    def test_verdict_order(self):
        self.assertEqual(ppa.path_verdict(2, False, False, True),
                         "not_resolved")
        self.assertEqual(ppa.path_verdict(6, False, False, True),
                         "inconclusive_pin_failed")
        self.assertEqual(ppa.path_verdict(6, True, False, True),
                         "inconclusive_no_wander")
        self.assertEqual(ppa.path_verdict(6, True, True, True), "nominated")
        self.assertEqual(ppa.path_verdict(6, True, True, False),
                         "none_nominated")


if __name__ == "__main__":
    unittest.main()
