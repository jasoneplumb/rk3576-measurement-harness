"""Governor-pin session analysis (issue #67, docs/preregistration-governor-pin.md):
the rules this registration adds on top of #67's — the eleventh validity
check, the alternating schedule, per-condition pair differences by
separation, P1-P9 and the five-valued governor_verdict — plus each
interpretation the analyzer header fixes before any window.

Synthetic files only — no hardware. The window path runs #67's frozen
window() and the real residency.delta() / drift_correlate.covariates().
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
import governor_pin_analyze as gpa
from test_drift_session_analyze import (BASE_UTC, NET_END, NET_START, NS,
                                        _utc, mark, snapshot, write_log)


def cpufreq(gov):
    return {"policy4": {"cur_khz": "2208000", "governor": gov,
                        "cpus": "4 5 6 7"},
            "policy0": {"cur_khz": "408000", "governor": "ondemand",
                        "cpus": "0 1 2 3"}}


class WindowTest(unittest.TestCase):
    """The per-window path, end to end on synthetic files."""

    LAUNCH = 1000.0

    def make(self, tmp, condition="PF", mark_gov=None, govlog=None,
             low_khz_end=50):
        want = gpa.CONDITIONS[condition]
        mark_gov = want if mark_gov is None else mark_gov
        if govlog is None:      # step 0: ~5 s before the arm's bracket start
            govlog = [{"utc": "x", "monotonic_s": self.LAUNCH + 5.0,
                       "requested": want, "read_back": want}]
        base = fea.utc_ns(BASE_UTC)
        t_start, t_end = self.LAUNCH + 45.0, self.LAUNCH + 285.0
        log = tmp / "log.jsonl"
        write_log(log, [(base + int((40.0 + 0.1 * i) * NS) - int(0.2 * NS),
                         5.0, 3.3 / 5.0, True) for i in range(2500)])
        s0 = snapshot(int(t_start * NS), a72_hi=100, dmc_1320_ms=1000)
        s1 = snapshot(int(t_end * NS), a72_hi=300, dmc_1320_ms=241000)
        s1["cpufreq"]["policy4"]["time_in_state"]["408000"] = low_khz_end
        m0 = mark("g_start", _utc(base, 45.0), t_start, s0, net=NET_START)
        m1 = mark("g_end", _utc(base, 285.0), t_end, s1,
                  thermal={"soc-thermal": 50400, "bigcore0": 52600},
                  net=NET_END)
        m0["cpufreq"], m1["cpufreq"] = cpufreq(mark_gov), cpufreq(mark_gov)
        marks = tmp / "marks.jsonl"
        marks.write_text(json.dumps(m0) + "\n" + json.dumps(m1) + "\n")
        offsets = tmp / "offsets.json"
        offsets.write_text(json.dumps(
            [{"offset_s": 0.2, "uncertainty_s": 0.14}] * 2))
        bracket = tmp / "live_run.json"
        bracket.write_text(json.dumps({"monotonic_span_ns": [
            int((self.LAUNCH + 10) * NS), int((self.LAUNCH + 360) * NS)]}))
        gl = tmp / "governor.jsonl"
        gl.write_text("".join(json.dumps(r) + "\n" for r in govlog))
        out = tmp / "w.json"
        gpa.window(type("A", (), {
            "log": str(log), "marks": str(marks), "offsets": str(offsets),
            "govlog": str(gl), "start_mark": "g_start", "end_mark": "g_end",
            "block": 1, "position": 2, "condition": condition,
            "bracket": [str(bracket)], "out": str(out)}))
        return json.loads(out.read_text())

    def test_valid_pf_window_carries_the_manipulation_share(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), low_khz_end=50)   # 408 kHz delta 0
            self.assertTrue(w["integrity"]["valid"], w["integrity"])
            self.assertTrue(w["integrity"]["governor_held"])
            self.assertEqual(w["condition"], "PF")
            self.assertEqual(w["arm"], "A0")
            self.assertEqual(w["a72_max_khz_share"], 1.0)
            # #67's ten checks are all still present, unchanged.
            for k in ("window_length_ok", "bracket_ok",
                      "mark_snapshot_complete", "offset_both_probes_ok"):
                self.assertIn(k, w["integrity"])

    def test_od_window_share_below_one_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), condition="OD", low_khz_end=60)
            self.assertTrue(w["integrity"]["valid"], w["integrity"])
            self.assertAlmostEqual(w["a72_max_khz_share"], 200 / 210)

    def test_marks_reading_the_other_governor_invalidate(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), condition="PF", mark_gov="ondemand")
            self.assertFalse(w["integrity"]["governor_held"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertTrue(w["integrity"]["coverage_ok"])  # power fine

    def test_missing_step0_write_invalidates(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), govlog=[])
            self.assertIsNone(w["governor"]["step0_write"])
            self.assertFalse(w["integrity"]["valid"])

    def test_read_back_mismatch_invalidates(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), govlog=[{
                "utc": "x", "monotonic_s": self.LAUNCH + 5.0,
                "requested": "performance", "read_back": "ondemand"}])
            self.assertFalse(w["governor"]["write_ok"])
            self.assertFalse(w["integrity"]["valid"])

    def test_predecessors_write_cannot_stand_in(self):
        # Interpretation 1: a write more than 120 s before the bracket start
        # belongs to an earlier window, even though it matches.
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), govlog=[{
                "utc": "x", "monotonic_s": self.LAUNCH + 10.0 - 400.0,
                "requested": "performance", "read_back": "performance"}])
            self.assertIsNone(w["governor"]["step0_write"])
            self.assertFalse(w["integrity"]["valid"])

    def test_latest_record_before_launch_is_the_step0_write(self):
        good = {"utc": "x", "requested": "performance",
                "read_back": "performance"}
        bad = {"utc": "x", "requested": "ondemand", "read_back": "ondemand"}
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), govlog=[{**bad, "monotonic_s": 1001.0},
                                           {**good, "monotonic_s": 1005.0}])
            self.assertTrue(w["integrity"]["valid"])
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), govlog=[{**good, "monotonic_s": 1001.0},
                                           {**bad, "monotonic_s": 1005.0}])
            self.assertFalse(w["integrity"]["valid"])
        with tempfile.TemporaryDirectory() as d:
            # A record after the arm launched is not step 0.
            w = self.make(Path(d), govlog=[{**good, "monotonic_s": 1011.0}])
            self.assertFalse(w["integrity"]["valid"])

    def test_unknown_condition_refused(self):
        with self.assertRaises(SystemExit):
            gpa.window(type("A", (), {"condition": "XX"}))


def win(block, pos, cond, power, valid=True, share=None, u_w=0.004,
        ddr=1.0, net=None):
    if share is None:
        share = 1.0 if cond == "PF" else 0.9
    return {"block": block, "position": pos, "arm": "A0", "condition": cond,
            "mean_power_w": power, "u_w": u_w, "v_ge_frac": 1.0,
            "mark_snapshot_s": [0.1, 0.1], "a72_max_khz_share": share,
            "covariates": {"a72_mean_khz": 2208000.0 if cond == "PF"
                           else 2000000.0},
            "ddr_top_share": ddr,
            "net": net or {"rx_bytes": 6000, "tx_bytes": 6000},
            "thermal_mean_c": 55.0 if cond == "PF" else 54.0,
            "excursions": {"duty": 0.001},
            "integrity": {"valid": valid}}


def session(od_diffs, pf_diffs, od_base=3.30, pf_base=3.25, pf_step=0.0):
    """One block per entry; each condition's pair is (base, base + diff),
    placed at the positions the block's orientation registers."""
    ws = []
    for i, (od, pf) in enumerate(zip(od_diffs, pf_diffs)):
        b = i + 1
        powers = {"OD": (od_base, od_base + od),
                  "PF": (pf_base + i * pf_step, pf_base + i * pf_step + pf)}
        for c in ("OD", "PF"):
            (p1, p2), _ = gpa.pair_positions(b, c)
            ws += [win(b, p1, c, powers[c][0]), win(b, p2, c, powers[c][1])]
    return ws


def run_report(windows):
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, w in enumerate(windows):
            p = Path(d) / f"w{i}.json"
            p.write_text(json.dumps(w))
            paths.append(str(p))
        out = Path(d) / "r.json"
        gpa.report(type("A", (), {"windows": paths, "out": str(out)}))
        return json.loads(out.read_text())


WANDER = [0.067, 0.043, 0.007, 0.020, 0.121, 0.026]   # #67's A0 pairs
STABLE = [0.005, 0.010, 0.003, 0.008, 0.012, 0.006]


class ScheduleTest(unittest.TestCase):
    def test_orientation_alternates(self):
        self.assertEqual(gpa.schedule(1), ("OD", "PF", "PF", "OD"))
        self.assertEqual(gpa.schedule(2), ("PF", "OD", "OD", "PF"))
        self.assertEqual(gpa.pair_positions(1, "OD"), ((1, 4), "bracketing"))
        self.assertEqual(gpa.pair_positions(1, "PF"), ((2, 3), "adjacent"))
        self.assertEqual(gpa.pair_positions(2, "PF"), ((1, 4), "bracketing"))
        self.assertEqual(gpa.pair_positions(2, "OD"), ((2, 3), "adjacent"))

    def test_registered_thresholds(self):
        self.assertEqual(gpa.P4_U_OD_MIN_W, 0.0273)
        self.assertEqual(gpa.P5_U_PF_MAX_W, 0.0148)
        self.assertEqual(gpa.P5_R_PF_MAX_W, 0.0409)
        self.assertEqual(gpa.P3_MAX_SHARE_MIN, 0.999)
        self.assertEqual(gpa.P8_DDR_SINGLE_OP_MIN, 0.999)
        self.assertEqual(gpa.P9_NET_MAX_BYTES, 1_000_000)


class ReportTest(unittest.TestCase):
    def test_supported_and_each_separation_has_three_pairs(self):
        r = run_report(session(WANDER, STABLE))
        self.assertEqual(r["governor_verdict"], "supported")
        sep = r["P6_separation"]
        for c in ("OD", "PF"):
            self.assertEqual((sep[c]["n_br"], sep[c]["n_adj"]), (3, 3))
        # OD brackets odd blocks (1, 3, 5), adjacent in even (2, 4, 6).
        self.assertAlmostEqual(sep["OD"]["u_br_w"], 0.121)
        self.assertAlmostEqual(sep["OD"]["u_adj_w"], 0.043)
        self.assertEqual(sep["reading"], "not_separation")
        self.assertEqual(r["predictions"]["P1_windows_valid"], "PASS")
        self.assertEqual(r["standing_floor_w"], 0.0273)

    def test_not_supported_when_pinned_still_wanders(self):
        r = run_report(session(WANDER, [0.005, 0.020, 0.003, 0.008, 0.012,
                                        0.006]))
        self.assertEqual(r["predictions"]["P5_u_pf_clause"], "FAIL")
        self.assertEqual(r["governor_verdict"], "not_supported")

    def test_range_clause_alone_fails_p5(self):
        # Every PF pair repeats, but PF drifts 10 mW per block: 50 mW range.
        r = run_report(session(WANDER, STABLE, pf_step=0.010))
        self.assertEqual(r["predictions"]["P5_u_pf_clause"], "PASS")
        self.assertEqual(r["predictions"]["P5_range_pf_clause"], "FAIL")
        self.assertEqual(r["governor_verdict"], "not_supported")

    def test_no_wander_is_inconclusive_not_a_pass(self):
        r = run_report(session(STABLE, STABLE))
        self.assertEqual(r["predictions"]["P4_wander_reproduces_unpinned"],
                         "FAIL")
        self.assertEqual(r["predictions"]["P5_pinned_repeats"], "PASS")
        self.assertEqual(r["governor_verdict"], "inconclusive_no_wander")

    def test_pin_failure_takes_precedence(self):
        ws = session(WANDER, STABLE)
        next(w for w in ws if w["condition"] == "PF")["a72_max_khz_share"] = 0.99
        r = run_report(ws)
        self.assertEqual(r["predictions"]["P3_pin_holds"], "FAIL")
        self.assertEqual(r["governor_verdict"], "inconclusive_pin_failed")

    def test_missing_pf_share_fails_p3_flagged(self):
        ws = session(WANDER, STABLE)
        next(w for w in ws if w["condition"] == "PF")["a72_max_khz_share"] = None
        r = run_report(ws)
        self.assertEqual(r["predictions"]["P3_pin_holds"], "FAIL")
        self.assertTrue(r["prediction_detail"]["P3_evidence_missing"])

    def test_od_shares_are_reported_not_judged(self):
        r = run_report(session(WANDER, STABLE))
        self.assertEqual(r["predictions"]["P3_pin_holds"], "PASS")
        self.assertEqual(r["prediction_detail"]["od_shares_reported"],
                         [0.9] * 12)

    def test_fewer_than_three_blocks_is_not_resolved(self):
        r = run_report(session(WANDER[:2], STABLE[:2]))
        self.assertEqual(r["governor_verdict"], "not_resolved")
        self.assertFalse(r["resolution"]["scatter_term_defined"])

    def test_wrong_orientation_invalidates_the_block(self):
        ws = session(WANDER, STABLE)
        for w in ws:            # block 2 run as if it were an odd block
            if w["block"] == 2:
                w["condition"] = gpa.schedule(1)[w["position"] - 1]
                w["a72_max_khz_share"] = 1.0 if w["condition"] == "PF" else 0.9
        r = run_report(ws)
        self.assertEqual(r["predictions"]["P3_pin_holds"], "PASS")
        self.assertFalse(r["blocks"]["2"]["schedule_ok"])
        self.assertFalse(r["blocks"]["2"]["valid"])
        self.assertEqual(r["resolution"]["n_blocks"], 5)

    def test_duplicate_position_invalidates_the_block(self):
        ws = session(WANDER, STABLE)
        ws.append(dict(ws[0]))
        r = run_report(ws)
        self.assertEqual(r["blocks"]["1"]["duplicate_positions"], [1])
        self.assertFalse(r["blocks"]["1"]["valid"])

    def test_invalid_window_drops_its_block_but_not_p8_p9(self):
        # Interpretation 2: P8/P9 judge every valid window; block stats need
        # valid blocks. A failing DDR share in a window of an invalidated
        # block still counts, because that window itself is valid.
        ws = session(WANDER, STABLE)
        ws[0]["integrity"]["valid"] = False         # block 1 invalid
        ws[1]["ddr_top_share"] = 0.99               # block 1, still valid
        r = run_report(ws)
        self.assertFalse(r["blocks"]["1"]["valid"])
        self.assertEqual(r["predictions"]["P1_windows_valid"], "FAIL")
        self.assertEqual(r["predictions"]["P8_ddr_held"], "FAIL")
        self.assertEqual(r["resolution"]["n_blocks"], 5)
        # With block 1 gone OD's 121 mW pair (block 5) still carries P4.
        self.assertEqual(r["governor_verdict"], "supported")

    def test_wifi_over_bound_fails_p9(self):
        ws = session(WANDER, STABLE)
        ws[3]["net"] = {"rx_bytes": 1_000_001, "tx_bytes": 10}
        r = run_report(ws)
        self.assertEqual(r["predictions"]["P9_wifi_quiet"], "FAIL")

    def test_direction_and_floor(self):
        r = run_report(session(WANDER, STABLE))
        res = r["resolution"]
        # PF base 50 mW below OD: pinned draws less.
        self.assertLess(res["mean_d_b_w"], 0)
        self.assertEqual(r["predictions"]["P7_pinned_draws_less"], "PASS")
        self.assertAlmostEqual(res["u_block_w"], 0.121)
        self.assertAlmostEqual(res["budget_w"], 0.008)
        self.assertEqual(res["floor_w"], max(res["budget_w"],
                                             res["scatter_term_w"],
                                             res["u_block_w"]))
        self.assertEqual(res["mean_d_b_resolved"],
                         abs(res["mean_d_b_w"]) > res["floor_w"])

    def test_pinned_drawing_more_fails_p7(self):
        r = run_report(session(WANDER, STABLE, pf_base=3.40))
        self.assertEqual(r["predictions"]["P7_pinned_draws_less"], "FAIL")

    def test_follows_switch(self):
        r = run_report(session(WANDER, STABLE))
        sw = {(w["block"], w["position"]): w["follows_switch"]
              for w in r["per_window"]}
        self.assertIsNone(sw[(1, 1)])
        self.assertEqual([sw[(1, i)] for i in (2, 3, 4)], [True, False, True])
        self.assertTrue(sw[(2, 1)])     # OD -> PF across the block boundary
        self.assertEqual([sw[(2, i)] for i in (2, 3, 4)], [True, False, True])

    def test_thermal_is_reported_by_condition_with_n(self):
        r = run_report(session(WANDER, STABLE))
        self.assertEqual(r["thermal_by_condition"]["PF"],
                         {"mean_c": 55.0, "n": 12})
        self.assertEqual(r["comparisons_made"], 2)
        self.assertNotIn("P7_thermal_stable", r["predictions"])


class ReadingTest(unittest.TestCase):
    def od(self, br, adj):
        return {"u_br_w": br, "u_adj_w": adj}

    def test_reading_rule(self):
        self.assertEqual(gpa.separation_reading(self.od(0.12, 0.03)),
                         "not_separation")
        self.assertEqual(gpa.separation_reading(self.od(0.12, 0.010)),
                         "needs_wider_separation")
        self.assertEqual(gpa.separation_reading(self.od(0.12, 0.020)),
                         "no_reading")
        self.assertEqual(gpa.separation_reading(self.od(0.020, 0.010)),
                         "no_reading")
        self.assertEqual(gpa.separation_reading(self.od(None, 0.03)),
                         "no_reading")

    def test_verdict_order(self):
        self.assertEqual(gpa.governor_verdict(2, False, False, False),
                         "not_resolved")
        self.assertEqual(gpa.governor_verdict(6, False, False, True),
                         "inconclusive_pin_failed")
        self.assertEqual(gpa.governor_verdict(6, True, False, True),
                         "inconclusive_no_wander")
        self.assertEqual(gpa.governor_verdict(6, True, True, True),
                         "supported")
        self.assertEqual(gpa.governor_verdict(6, True, True, False),
                         "not_supported")


if __name__ == "__main__":
    unittest.main()
