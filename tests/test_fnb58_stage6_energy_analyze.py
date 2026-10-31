"""Stage 6 duty-cycled energy analysis (issue #60): the rules this experiment
adds on top of #56's — 600 s window bounds, the monotonic bracketing check,
per-arm aggregation over two passes, the repeatability floor, and the
registered predictions P1-P7 with their closing verdicts.

Synthetic files only — no hardware, no hidapi.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import fnb58_energy_analyze as fea
import fnb58_stage6_energy_analyze as s6e

NS = 1_000_000_000
BASE_UTC = "2026-10-31T12:00:00Z"
# #56's measured figures, which the predictions are calibrated against.
I0_W, A0_W = 2.971, 3.285


def write_log(path, packets):
    """packets: (ns, v, a, crc_ok); one sample per packet is enough."""
    lines = [json.dumps({"type": "meta", "event": "start", "host_ns": 0})]
    lines += [json.dumps({"type": "sample", "packet_ns": ns, "idx": 0,
                          "v": v, "a": a, "w": round(v * a, 6),
                          "dp": 0.0, "dn": 0.0, "temp_c": 30.0,
                          "crc_ok": ok}) for ns, v, a, ok in packets]
    lines.append(json.dumps({"type": "meta", "event": "stop", "packets": 1,
                             "crc_bad": 0}))
    path.write_text("\n".join(lines) + "\n")


class BracketSpanTest(unittest.TestCase):
    def test_pipeline_arm_span(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "live_run.json"
            p.write_text(json.dumps({"monotonic_span_ns": [10 * NS, 730 * NS]}))
            self.assertEqual(s6e.bracket_span([str(p)]), [10 * NS, 730 * NS])

    def test_idle_arm_two_snapshots(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "pre.json", Path(d) / "post.json"
            a.write_text(json.dumps({"monotonic_ns": 5 * NS}))
            b.write_text(json.dumps({"monotonic_ns": 725 * NS}))
            self.assertEqual(s6e.bracket_span([str(a), str(b)]),
                             [5 * NS, 725 * NS])

    def test_missing_or_unusable_files_give_none(self):
        with tempfile.TemporaryDirectory() as d:
            only = Path(d) / "one.json"
            only.write_text(json.dumps({"monotonic_ns": 5 * NS}))
            self.assertIsNone(s6e.bracket_span([str(only)]))
            self.assertIsNone(s6e.bracket_span([str(Path(d) / "absent.json")]))
            self.assertIsNone(s6e.bracket_span([]))


class WindowTest(unittest.TestCase):
    """One synthetic 600 s window per arm/pass, at constant power."""

    def make(self, tmp, arm, pass_n, power_w, window_s=600.0,
             span_s=(10.0, 730.0), probes=2, offset=0.2):
        tag = f"s6e_p{pass_n}_{arm}"
        base = fea.utc_ns(BASE_UTC)
        launch_mono = 1000.0                 # board CLOCK_MONOTONIC at launch
        start_mono = launch_mono + 45.0      # registered settle
        # Packets cover the window with 5 s to spare on each side.
        log = tmp / f"{tag}.jsonl"
        write_log(log, [(base + int((40.0 + 0.1 * i) * NS) - int(offset * NS),
                         5.0, power_w / 5.0, True)
                        for i in range(int((window_s + 10) / 0.1))])
        marks = tmp / f"{tag}_marks.jsonl"
        marks.write_text(
            json.dumps({"label": f"{tag}_start", "utc": _utc(base, 45.0),
                        "monotonic_s": start_mono}) + "\n" +
            json.dumps({"label": f"{tag}_end",
                        "utc": _utc(base, 45.0 + window_s),
                        "monotonic_s": start_mono + window_s}) + "\n")
        offsets = tmp / f"{tag}_offsets.json"
        offsets.write_text(json.dumps(
            [{"offset_s": offset, "uncertainty_s": 0.14}] * probes))
        bracket = tmp / f"{tag}_live_run.json"
        bracket.write_text(json.dumps({"monotonic_span_ns": [
            int((launch_mono + span_s[0]) * NS),
            int((launch_mono + span_s[1]) * NS)]}))
        out = tmp / f"{tag}_window.json"
        s6e.window(type("A", (), {
            "log": str(log), "marks": str(marks), "offsets": str(offsets),
            "start_mark": f"{tag}_start", "end_mark": f"{tag}_end",
            "arm": arm, "pass_n": pass_n, "bracket": [str(bracket)],
            "out": str(out)}))
        return json.loads(out.read_text())

    def test_valid_window(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), "A0", 1, A0_W)
            self.assertTrue(w["integrity"]["valid"], w["integrity"])
            self.assertAlmostEqual(w["mean_power_w"], A0_W, places=3)
            self.assertAlmostEqual(w["window_s"], 600.0, places=3)
            # 2 * 0.14 / 600 dominates the registered budget at this length.
            self.assertLess(w["rel_uncertainty"], 0.0006)
            self.assertEqual(w["v_ge_frac"], 1.0)

    def test_window_outside_600_s_bound_is_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), "A0", 1, A0_W, window_s=1800.0,
                          span_s=(10.0, 1900.0))
            self.assertFalse(w["integrity"]["window_length_ok"])
            self.assertFalse(w["integrity"]["valid"])
            # #56's bound would have accepted it; this registration does not.
            self.assertTrue(fea.WINDOW_BOUNDS_S[0] <= w["window_s"]
                            <= fea.WINDOW_BOUNDS_S[1])

    def test_arm_span_not_covering_the_window_is_invalid(self):
        # The arm exited 100 s before the end mark: condition not held.
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), "C1000", 1, A0_W, span_s=(10.0, 545.0))
            self.assertFalse(w["integrity"]["bracket_ok"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertTrue(w["integrity"]["coverage_ok"])   # data itself fine

    def test_single_offset_probe_is_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), "A0", 1, A0_W, probes=1)
            self.assertFalse(w["integrity"]["offset_both_probes_ok"])
            self.assertFalse(w["integrity"]["valid"])


def _utc(base_ns, offset_s):
    import datetime
    dt = (datetime.datetime(1970, 1, 1)
          + datetime.timedelta(seconds=base_ns / 1e9 + offset_s))
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def stub_window(arm, pass_n, power_w, u_w=0.0005, valid=True, v_ge=1.0):
    """A window record as `window` writes one, for report-level rules."""
    return {"arm": arm, "pass": pass_n, "window_s": 600.0,
            "mean_power_w": power_w, "u_w": u_w, "rel_uncertainty": 0.0005,
            "coverage": 0.9999, "crc_bad_fraction": 0.0, "v_ge_frac": v_ge,
            "integrity": {"valid": valid}}


STAGE6_ALL_PASS = {"predictions": {k: {"result": "PASS"}
                                   for k in s6e.STAGE6_PREDICTIONS}}


class ReportTest(unittest.TestCase):
    def run_report(self, windows, stage6=STAGE6_ALL_PASS):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            paths = []
            for i, w in enumerate(windows):
                p = tmp / f"w{i}.json"
                p.write_text(json.dumps(w))
                paths.append(str(p))
            s6_path = None
            if stage6 is not None:
                s6_path = str(tmp / "stage6.json")
                Path(s6_path).write_text(json.dumps(stage6))
            out = tmp / "report.json"
            s6e.report(type("A", (), {"windows": paths,
                                      "stage6_report": s6_path,
                                      "out": str(out)}))
            return json.loads(out.read_text())

    def null_session(self, jitter=0.0):
        """Twelve windows where batching changes nothing beyond `jitter`."""
        ws = []
        for p in (1, 2):
            ws.append(stub_window("I0", p, I0_W + (p - 1) * jitter))
            for arm in ("A0",) + s6e.BATCHED_ARMS:
                ws.append(stub_window(arm, p, A0_W + (p - 1) * jitter))
        return ws

    def test_null_is_answered_and_bounded(self):
        r = self.run_report(self.null_session(jitter=0.004))
        self.assertEqual(r["predictions"]["P1_windows_valid"], "PASS")
        self.assertEqual(r["predictions"]["P2_rail_held"], "PASS")
        self.assertEqual(r["predictions"]["P3_idle_consistent_with_56"],
                         "PASS")
        self.assertEqual(
            r["predictions"]["P4_pipeline_increment_reproduces"], "PASS")
        self.assertEqual(r["predictions"]["P5_batching_null_bounded"], "PASS")
        # Nothing resolved, so the shape prediction must not collect a PASS.
        self.assertEqual(r["predictions"]["P6_savings_ordered"], "VACUOUS")
        self.assertEqual(r["predictions"]["P7_stage6_regimes_reproduce"],
                         "PASS")
        self.assertEqual(r["batching_saves_power"], "no")
        self.assertTrue(r["question_answered"])
        # The bound is the floor, which repeatability sets, not the budget.
        self.assertAlmostEqual(r["repeatability"]["u_repeat_w"], 0.004,
                               places=6)
        self.assertAlmostEqual(r["no_difference_larger_than_w"], 0.004,
                               places=6)

    def test_repeatability_floor_beats_the_budget(self):
        # A 20 mW arm difference with 1 mW budgets but 50 mW drift: the
        # registered floor says NOT resolved.
        ws = self.null_session()
        ws = [w for w in ws if not (w["arm"] == "C1000")]
        ws += [stub_window("C1000", 1, A0_W - 0.020),
               stub_window("C1000", 2, A0_W - 0.020)]
        ws = [w for w in ws if not (w["arm"] == "I0" and w["pass"] == 2)]
        ws += [stub_window("I0", 2, I0_W + 0.050)]      # the drift evidence
        r = self.run_report(ws)
        self.assertAlmostEqual(r["repeatability"]["u_repeat_w"], 0.050,
                               places=6)
        self.assertEqual(r["repeatability"]["from_arm"], "I0")
        inc = r["increments"]["C1000_minus_A0"]
        self.assertAlmostEqual(inc["delta_w"], -0.020, places=6)
        self.assertLess(inc["budget_w"], 0.003)
        self.assertAlmostEqual(inc["floor_w"], 0.050, places=6)
        self.assertFalse(inc["resolved"])
        self.assertEqual(r["batching_saves_power"], "no")

    def test_resolved_saving_engages_the_shape_prediction(self):
        ws = [w for w in self.null_session() if w["arm"] not in
              ("B1000", "C1000", "C200", "B200")]
        for p in (1, 2):
            ws += [stub_window("B200", p, A0_W - 0.010),
                   stub_window("C200", p, A0_W - 0.020),
                   stub_window("B1000", p, A0_W - 0.030),
                   stub_window("C1000", p, A0_W - 0.040)]
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P5_batching_null_bounded"], "PASS")
        self.assertEqual(r["predictions"]["P6_savings_ordered"], "PASS")
        self.assertEqual(r["batching_saves_power"], "yes")
        self.assertEqual(sorted(r["resolution"]["resolved_batched_arms"]),
                         ["B1000", "B200", "C1000", "C200"])

    def test_out_of_order_saving_fails_the_shape_prediction(self):
        ws = [w for w in self.null_session() if w["arm"] not in
              ("B1000", "C1000", "C200", "B200")]
        for p in (1, 2):
            ws += [stub_window("B200", p, A0_W - 0.040),   # 200 ms saves most
                   stub_window("C200", p, A0_W - 0.030),
                   stub_window("B1000", p, A0_W - 0.020),
                   stub_window("C1000", p, A0_W - 0.010)]
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P6_savings_ordered"], "FAIL")
        self.assertEqual(r["batching_saves_power"], "yes")

    def test_batching_that_costs_power_is_a_finding(self):
        ws = [w for w in self.null_session() if w["arm"] != "C1000"]
        for p in (1, 2):
            ws.append(stub_window("C1000", p, A0_W + 0.150))
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P5_batching_null_bounded"], "FAIL")
        self.assertEqual(r["batching_saves_power"], "costs")
        self.assertTrue(r["question_answered"])   # answered, just not a null
        self.assertAlmostEqual(r["no_difference_larger_than_w"], 0.150,
                               places=6)

    def test_missing_arm_is_not_answered(self):
        ws = [w for w in self.null_session() if w["arm"] != "B1000"]
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P1_windows_valid"], "FAIL")
        self.assertEqual(r["batching_saves_power"], "not_resolved")
        self.assertFalse(r["question_answered"])
        self.assertIsNone(r["no_difference_larger_than_w"])

    def test_invalid_window_fails_p1_but_single_pass_still_reports(self):
        # Pass 2's C200 window is invalid: the arm keeps pass 1 only, so
        # u_repeat no longer draws on it and P1 records the failure.
        ws = [w for w in self.null_session()
              if not (w["arm"] == "C200" and w["pass"] == 2)]
        ws.append(stub_window("C200", 2, A0_W, valid=False))
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P1_windows_valid"], "FAIL")
        self.assertEqual(r["arms"]["C200"]["valid_windows"], 1)
        self.assertIsNone(r["arms"]["C200"]["pass_diff_w"])
        self.assertIsNotNone(r["increments"]["C200_minus_A0"]["delta_w"])

    def test_rail_failure_fails_p2(self):
        ws = [w for w in self.null_session() if not (w["arm"] == "A0"
                                                     and w["pass"] == 1)]
        ws.append(stub_window("A0", 1, A0_W, v_ge=0.80))
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P2_rail_held"], "FAIL")
        self.assertFalse(r["question_answered"])

    def test_idle_off_reference_fails_p3_and_p4(self):
        ws = [w for w in self.null_session() if w["arm"] != "I0"]
        for p in (1, 2):
            ws.append(stub_window("I0", p, 2.50))   # 0.47 W below #56's E3
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P3_idle_consistent_with_56"],
                         "FAIL")
        # A0 - I0 is then 0.785 W, outside the registered [0.20, 0.42] band.
        self.assertEqual(
            r["predictions"]["P4_pipeline_increment_reproduces"], "FAIL")

    def test_missing_stage6_report_fails_p7_only(self):
        r = self.run_report(self.null_session(), stage6=None)
        self.assertEqual(r["predictions"]["P7_stage6_regimes_reproduce"],
                         "FAIL")
        self.assertTrue(r["question_answered"])     # P7 does not gate it
        self.assertEqual(r["batching_saves_power"], "no")

    def test_one_failing_stage6_prediction_fails_p7(self):
        s6 = {"predictions": {k: {"result": "PASS"}
                              for k in s6e.STAGE6_PREDICTIONS}}
        s6["predictions"]["P8_npu_runtime_pm"] = {"result": "FAIL"}
        r = self.run_report(self.null_session(), stage6=s6)
        self.assertEqual(r["predictions"]["P7_stage6_regimes_reproduce"],
                         "FAIL")


class InheritedConstantsTest(unittest.TestCase):
    def test_56_machinery_is_reused_not_restated(self):
        for name in ("GAP_S", "MIN_COVERAGE", "MAX_CRC_BAD_FRAC",
                     "MAX_OFFSET_UNC_S", "MAX_OFFSET_SPREAD_S", "RAIL_MIN_V"):
            self.assertFalse(hasattr(s6e, name),
                             f"{name} must come from fnb58_energy_analyze")

    def test_window_bound_is_the_new_one(self):
        self.assertEqual(s6e.WINDOW_BOUNDS_S, (580.0, 660.0))
        self.assertNotEqual(s6e.WINDOW_BOUNDS_S, fea.WINDOW_BOUNDS_S)


if __name__ == "__main__":
    unittest.main()
