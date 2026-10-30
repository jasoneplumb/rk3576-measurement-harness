"""FNB58 energy analysis (issue #56): integration, gaps, CRC exclusion,
offset resolution, mark mapping, and the registered prediction rules.

Pure functions plus the two subcommands run on synthetic files — no
hardware, no hidapi.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import fnb58_energy_analyze as fea
from host_board_clock_offset import pick_round

NS = 1_000_000_000


def sample(packet_ns, v, a, crc_ok=True):
    return {"type": "sample", "packet_ns": packet_ns, "idx": 0,
            "v": v, "a": a, "w": round(v * a, 5), "dp": 0.0, "dn": 0.0,
            "temp_c": 27.0, "crc_ok": crc_ok}


def write_log(path, packets):
    """packets: list of (ns, v, a, crc_ok). One sample per packet is enough."""
    lines = [json.dumps({"type": "meta", "event": "start", "host_ns": 0})]
    lines += [json.dumps(sample(*p)) for p in packets]
    lines.append(json.dumps({"type": "meta", "event": "stop", "host_ns": 1}))
    path.write_text("\n".join(lines) + "\n")


class IntegrateTest(unittest.TestCase):
    def packets(self, triples):
        return [{"ns": ns, "w": w, "vs": [v]} if w is not None else
                {"ns": ns, "w": None, "vs": []}
                for ns, w, v in triples]

    def test_constant_power(self):
        # 3 W for 10 s at 10 Hz packets -> 30 J over 10 s covered
        pts = self.packets([(int(i * 0.1 * NS), 3.0, 5.0) for i in range(101)])
        r = fea.integrate(pts, 0, 10 * NS)
        self.assertAlmostEqual(r["energy_j"], 30.0, places=6)
        self.assertAlmostEqual(r["covered_s"], 10.0, places=6)
        self.assertAlmostEqual(r["gap_s"], 0.0, places=6)

    def test_gap_contributes_no_energy(self):
        # 0..2 s sampled, 2..8 s silent (gap), 8..10 s sampled
        pts = self.packets([(int(t * 0.1 * NS), 3.0, 5.0) for t in range(21)]
                           + [(int((80 + t) * 0.1 * NS), 3.0, 5.0)
                              for t in range(21)])
        r = fea.integrate(pts, 0, 10 * NS)
        self.assertAlmostEqual(r["covered_s"], 4.0, places=6)
        self.assertAlmostEqual(r["energy_j"], 12.0, places=6)
        self.assertAlmostEqual(r["gap_s"], 6.0, places=6)

    def test_crc_bad_packets_excluded_and_counted(self):
        pts = self.packets([(0, 3.0, 5.0), (int(0.1 * NS), None, 0.0),
                            (int(0.2 * NS), 3.0, 5.0)])
        r = fea.integrate(pts, 0, int(0.2 * NS))
        self.assertEqual(r["crc_bad_packets"], 1)
        # valid neighbours are 0.2 s apart (<= GAP_S) so still integrated
        self.assertAlmostEqual(r["energy_j"], 0.6, places=6)

    def test_rail_stats(self):
        pts = self.packets([(0, 3.0, 5.0), (int(0.1 * NS), 3.0, 4.5)])
        r = fea.integrate(pts, 0, int(0.1 * NS))
        self.assertEqual(r["v_min"], 4.5)
        self.assertEqual(r["v_ge_frac"], 0.5)


class OffsetTest(unittest.TestCase):
    def test_median_and_worst_uncertainty(self):
        r = fea.resolve_offset([{"offset_s": 0.10, "uncertainty_s": 0.02},
                                {"offset_s": 0.30, "uncertainty_s": 0.01},
                                {"offset_s": 0.20, "uncertainty_s": 0.03}])
        self.assertEqual(r["offset_s"], 0.20)
        self.assertEqual(r["uncertainty_s"], 0.03)
        self.assertAlmostEqual(r["spread_s"], 0.20)

    def test_pick_round_uses_min_rtt(self):
        r = pick_round([(0, 5 * NS, 2 * NS),            # rtt 2 s
                        (10 * NS, 11 * NS + NS // 2, 11 * NS)])  # rtt 1 s
        self.assertAlmostEqual(r["rtt_s"], 1.0)
        self.assertAlmostEqual(r["offset_s"], 1.0)   # 11.5 - 10.5
        self.assertAlmostEqual(r["uncertainty_s"], 0.5)


class UtcTest(unittest.TestCase):
    def test_parses_board_mark_stamps(self):
        with_ms = fea.utc_ns("2026-10-30T16:54:52.123Z")
        without = fea.utc_ns("2026-10-30T16:54:52Z")
        self.assertEqual(with_ms - without, 123_000_000)


class WindowAndReportTest(unittest.TestCase):
    def make_window(self, tmp, name, power_w, t0_s=100.0, t1_s=1900.0):
        """A synthetic valid window at constant power; returns the out path."""
        # Board clock = host clock + 0.2 s; marks in board UTC.
        base = fea.utc_ns("2026-10-30T12:00:00Z")
        off = 0.2
        log = tmp / f"{name}.jsonl"
        pkts = [(base + int((t0_s - 5 + 0.1 * i) * NS) - int(off * NS),
                 5.0, power_w / 5.0, True)
                for i in range(int((t1_s - t0_s + 10) / 0.1))]
        write_log(log, pkts)
        marks = tmp / f"{name}_marks.jsonl"
        marks.write_text(
            json.dumps({"label": "a", "utc": "2026-10-30T12:01:40.000Z",
                        "monotonic_s": t0_s}) + "\n" +
            json.dumps({"label": "b",
                        "utc": "2026-10-30T12:31:40.000Z",
                        "monotonic_s": t1_s}) + "\n")
        offsets = tmp / f"{name}_offsets.json"
        offsets.write_text(json.dumps(
            [{"offset_s": off, "uncertainty_s": 0.01},
             {"offset_s": off, "uncertainty_s": 0.01}]))
        out = tmp / f"{name}_w.json"
        args = type("A", (), {"log": str(log), "marks": str(marks),
                              "offsets": str(offsets), "start_mark": "a",
                              "end_mark": "b", "run": name,
                              "out": str(out)})
        fea.window(args)
        return out

    def test_window_and_report_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            e1 = self.make_window(tmp, "E1", 2.95)
            e2 = self.make_window(tmp, "E2", 3.30)
            e3 = self.make_window(tmp, "E3", 2.95)
            w1 = json.loads(e1.read_text())
            self.assertTrue(w1["integrity"]["valid"], w1["integrity"])
            self.assertAlmostEqual(w1["mean_power_w"], 2.95, places=3)
            self.assertAlmostEqual(w1["window_s"], 1800.0, places=3)
            rep = tmp / "report.json"
            args = type("A", (), {"e1": str(e1), "e2": str(e2),
                                  "e3": str(e3), "out": str(rep)})
            fea.report(args)
            r = json.loads(rep.read_text())
            self.assertTrue(r["all_runs_valid"])
            for p in ("P1_idle_in_band", "P2_pipeline_resolved",
                      "P3_rail_held", "P4_cross_instrument",
                      "P5_sampling_health"):
                self.assertEqual(r["predictions"][p], "PASS", p)
            self.assertTrue(r["method_adopted"])
            self.assertTrue(r["question_answered"])
            self.assertTrue(r["increments"]["e2_minus_e3"]["resolved"])

    def test_valid_windows_with_failed_prediction_are_not_answered(self):
        # Registered rule: answered iff all windows valid AND P1-P5 resolve.
        # Here every window is valid but E1 sits outside P1's band (and so
        # outside P4's tolerance), so the question is not answered.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            e1 = self.make_window(tmp, "E1", 4.00)
            e2 = self.make_window(tmp, "E2", 3.30)
            e3 = self.make_window(tmp, "E3", 2.95)
            rep = tmp / "report.json"
            fea.report(type("A", (), {"e1": str(e1), "e2": str(e2),
                                      "e3": str(e3), "out": str(rep)}))
            r = json.loads(rep.read_text())
            self.assertTrue(r["all_runs_valid"])
            self.assertEqual(r["predictions"]["P1_idle_in_band"], "FAIL")
            self.assertEqual(r["predictions"]["P4_cross_instrument"], "FAIL")
            self.assertFalse(r["question_answered"])
            self.assertFalse(r["method_adopted"])

    def test_invalid_window_flows_through_report_without_crash(self):
        # E1's capture is empty inside the window (e.g. a full meter wedge):
        # the window reports invalid with mean_power_w None, and report()
        # still writes a report with P1/P4 FAIL — never a TypeError.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            e2 = self.make_window(tmp, "E2", 3.30)
            e3 = self.make_window(tmp, "E3", 2.95)
            log = tmp / "E1.jsonl"
            write_log(log, [(0, 5.0, 0.6, True)])   # one packet, far outside
            marks = tmp / "E1_marks.jsonl"
            marks.write_text(json.dumps(
                {"label": "a", "utc": "2026-10-30T12:01:40.000Z",
                 "monotonic_s": 0}) + "\n" + json.dumps(
                {"label": "b", "utc": "2026-10-30T12:31:40.000Z",
                 "monotonic_s": 1800}) + "\n")
            offsets = tmp / "E1_offsets.json"
            offsets.write_text(json.dumps(
                [{"offset_s": 0.2, "uncertainty_s": 0.01},
                 {"offset_s": 0.2, "uncertainty_s": 0.01}]))
            e1 = tmp / "E1_w.json"
            fea.window(type("A", (), {
                "log": str(log), "marks": str(marks),
                "offsets": str(offsets), "start_mark": "a",
                "end_mark": "b", "run": "E1", "out": str(e1)}))
            w1 = json.loads(e1.read_text())
            self.assertFalse(w1["integrity"]["valid"])
            self.assertIsNone(w1["mean_power_w"])
            rep = tmp / "report.json"
            fea.report(type("A", (), {"e1": str(e1), "e2": str(e2),
                                      "e3": str(e3), "out": str(rep)}))
            r = json.loads(rep.read_text())
            self.assertFalse(r["all_runs_valid"])
            self.assertEqual(r["predictions"]["P1_idle_in_band"], "FAIL")
            self.assertEqual(r["predictions"]["P4_cross_instrument"], "FAIL")
            self.assertFalse(r["increments"]["e3_minus_e1"]["resolved"])

    def test_missing_mark_reports_invalid_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            log = tmp / "x.jsonl"
            write_log(log, [(0, 5.0, 0.6, True)])
            marks = tmp / "marks.jsonl"
            marks.write_text(json.dumps(
                {"label": "a", "utc": "2026-10-30T12:00:00Z",
                 "monotonic_s": 0}) + "\n")
            offsets = tmp / "offsets.json"
            offsets.write_text(json.dumps(
                [{"offset_s": 0.0, "uncertainty_s": 0.01}]))
            out = tmp / "w.json"
            fea.window(type("A", (), {
                "log": str(log), "marks": str(marks),
                "offsets": str(offsets), "start_mark": "a",
                "end_mark": "MISSING", "run": "X", "out": str(out)}))
            w = json.loads(out.read_text())
            self.assertFalse(w["integrity"]["marks_present"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertIsNone(w["mean_power_w"])

    def test_empty_offsets_reports_invalid_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            log = tmp / "x.jsonl"
            write_log(log, [(0, 5.0, 0.6, True)])
            marks = tmp / "marks.jsonl"
            marks.write_text(json.dumps(
                {"label": "a", "utc": "2026-10-30T12:00:00Z",
                 "monotonic_s": 0}) + "\n" + json.dumps(
                {"label": "b", "utc": "2026-10-30T12:30:00Z",
                 "monotonic_s": 1800}) + "\n")
            offsets = tmp / "offsets.json"
            offsets.write_text("[]")
            out = tmp / "w.json"
            fea.window(type("A", (), {
                "log": str(log), "marks": str(marks),
                "offsets": str(offsets), "start_mark": "a",
                "end_mark": "b", "run": "X", "out": str(out)}))
            w = json.loads(out.read_text())
            self.assertFalse(w["integrity"]["offset_unc_ok"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertIsNone(w["mean_power_w"])

    def test_single_offset_probe_fails_validity(self):
        # One probe has spread 0.0, which must not count as bracketing.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            base = fea.utc_ns("2026-10-30T12:00:00Z")
            log = tmp / "x.jsonl"
            write_log(log, [(base + int((95 + 0.1 * i) * NS), 5.0, 0.59, True)
                            for i in range(18100)])
            marks = tmp / "marks.jsonl"
            marks.write_text(json.dumps(
                {"label": "a", "utc": "2026-10-30T12:01:40.000Z",
                 "monotonic_s": 100}) + "\n" + json.dumps(
                {"label": "b", "utc": "2026-10-30T12:31:40.000Z",
                 "monotonic_s": 1900}) + "\n")
            offsets = tmp / "offsets.json"
            offsets.write_text(json.dumps(
                [{"offset_s": 0.0, "uncertainty_s": 0.01}]))
            out = tmp / "w.json"
            fea.window(type("A", (), {
                "log": str(log), "marks": str(marks),
                "offsets": str(offsets), "start_mark": "a",
                "end_mark": "b", "run": "X", "out": str(out)}))
            w = json.loads(out.read_text())
            self.assertFalse(w["integrity"]["offset_both_probes_ok"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertTrue(w["integrity"]["coverage_ok"])  # data itself fine

    def test_unresolved_increment(self):
        # The registered rule compares |delta| to the summed uncertainties.
        inc = fea.increment({"mean_power_w": 2.952, "u_w": 0.010},
                            {"mean_power_w": 2.950, "u_w": 0.010})
        self.assertFalse(inc["resolved"])
        inc = fea.increment({"mean_power_w": 3.000, "u_w": 0.010},
                            {"mean_power_w": 2.950, "u_w": 0.010})
        self.assertTrue(inc["resolved"])


if __name__ == "__main__":
    unittest.main()
