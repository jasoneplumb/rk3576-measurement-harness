"""Drift session analysis (issue #67): the rules this registration adds on top
of #60's — the [230, 270] s bound, the tenth validity check, the A/B/B/A block
statistics, u_block over both arms, the resolution rule, P1-P9 and the
floor_lowered closing rule — plus each interpretation the analyzer header
fixes before any window.

Synthetic files only — no hardware, no hidapi. The window path runs the real
residency.delta() and drift_correlate.covariates(), not mocks of them.
"""
import datetime
import json
import math
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import drift_session_analyze as dsa
import fnb58_energy_analyze as fea
import fnb58_stage6_energy_analyze as s6e

NS = 1_000_000_000
BASE_UTC = "2026-11-01T12:00:00Z"


def _utc(base_ns, offset_s):
    dt = (datetime.datetime(1970, 1, 1)
          + datetime.timedelta(seconds=base_ns / 1e9 + offset_s))
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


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


def snapshot(mono_ns, a72_hi=100, dmc_1320_ms=1000, dmc_2736_ms=0):
    """A minimal residency.snapshot() that residency.delta() and
    drift_correlate.covariates() both accept. Counters scale with time."""
    return {
        "monotonic_ns": mono_ns, "utc": "x", "clock_ticks_per_s": 100,
        "cpuidle": {"cpu4": [{"state": "state1", "name": "cpu-sleep",
                              "latency_us": 370, "residency_us": 900,
                              "usage": mono_ns // 10**6,
                              "time_us": mono_ns // 2000, "above": 0,
                              "below": 0, "rejected": 0, "disable": 0}]},
        "cpufreq": {
            "policy4": {"related_cpus": "4 5 6 7", "governor": "ondemand",
                        "cur_khz": 2208000, "total_trans": 10,
                        "time_in_state": {"408000": 50, "2208000": a72_hi}},
            "policy0": {"related_cpus": "0 1 2 3", "governor": "ondemand",
                        "cur_khz": 408000, "total_trans": 5,
                        "time_in_state": {"408000": a72_hi, "2016000": 10}}},
        "devfreq": {"dmc": {"governor": "dmc_ondemand",
                            "cur_freq": 1320000000, "total_trans": 0,
                            "time_ms": {"1320000000": dmc_1320_ms,
                                        "2736000000": dmc_2736_ms}}},
        "runtime_pm": {}, "interrupts": {},
        "stat": {"cpu": {}, "ctxt": mono_ns // 10**7,
                 "intr": mono_ns // 10**7, "processes": 0},
        "process": {},
    }


def mark(label, utc, mono_s, snap, thermal=None, net=None, snapshot_s=0.3):
    return {"label": label, "utc": utc, "monotonic_s": mono_s,
            "cpufreq": {}, "devfreq_hz": {},
            "thermal_mc": ({"soc-thermal": 50000, "bigcore0": 52000}
                           if thermal is None else thermal),
            "net": net, "wifi_link": None, "residency": snap,
            "snapshot_s": snapshot_s}


NET_START = {"wlan0": {"rx_bytes": 100, "tx_bytes": 200, "rx_packets": 1,
                       "tx_packets": 1},
             "lo": {"rx_bytes": 0, "tx_bytes": 0, "rx_packets": 0,
                    "tx_packets": 0}}
NET_END = {"wlan0": {"rx_bytes": 600, "tx_bytes": 900, "rx_packets": 5,
                     "tx_packets": 6},
           "lo": {"rx_bytes": 5_000_000, "tx_bytes": 5_000_000,
                  "rx_packets": 9, "tx_packets": 9}}


class WindowTest(unittest.TestCase):
    """The per-window path, end to end on synthetic files."""

    def make(self, tmp, window_s=240.0, start_thermal=None, net=True,
             end_snap_before_start=False, power_w=3.300):
        base = fea.utc_ns(BASE_UTC)
        launch = 1000.0
        t_start, t_end = launch + 45.0, launch + 45.0 + window_s
        log = tmp / "log.jsonl"
        write_log(log, [(base + int((40.0 + 0.1 * i) * NS) - int(0.2 * NS),
                         5.0, power_w / 5.0, True)
                        for i in range(int((window_s + 10) / 0.1))])
        start_snap = snapshot(int(t_start * NS), a72_hi=100,
                              dmc_1320_ms=1000)
        end_snap = snapshot(int((t_start - 1 if end_snap_before_start
                                 else t_end) * NS), a72_hi=300,
                            dmc_1320_ms=1000 + int(window_s * 1000))
        marks = tmp / "marks.jsonl"
        marks.write_text("\n".join(json.dumps(m) for m in (
            mark("d_start", _utc(base, 45.0), t_start, start_snap,
                 thermal=start_thermal, net=NET_START if net else {}),
            mark("d_end", _utc(base, 45.0 + window_s), t_end, end_snap,
                 thermal={"soc-thermal": 50400, "bigcore0": 52600},
                 net=NET_END if net else {}))) + "\n")
        offsets = tmp / "offsets.json"
        offsets.write_text(json.dumps(
            [{"offset_s": 0.2, "uncertainty_s": 0.14}] * 2))
        bracket = tmp / "live_run.json"
        bracket.write_text(json.dumps({"monotonic_span_ns": [
            int((launch + 10) * NS), int((launch + 45 + window_s + 75) * NS)]}))
        out = tmp / "w.json"
        dsa.window(type("A", (), {
            "log": str(log), "marks": str(marks), "offsets": str(offsets),
            "start_mark": "d_start", "end_mark": "d_end", "block": 1,
            "position": 1, "arm": "A0", "bracket": [str(bracket)],
            "out": str(out)}))
        return json.loads(out.read_text())

    def test_valid_240_s_window_with_instrumented_marks(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d))
            self.assertTrue(w["integrity"]["valid"], w["integrity"])
            self.assertAlmostEqual(w["mean_power_w"], 3.300, places=3)
            self.assertAlmostEqual(w["window_s"], 240.0, places=3)
            # Covariates came from the real residency.delta + covariates.
            self.assertIsNotNone(w["covariates"])
            self.assertIn("a72_mean_khz", w["covariates"])
            self.assertEqual(w["ddr_top_share"], 1.0)
            # Thermal: mean of the two marks over zones present at both.
            self.assertAlmostEqual(w["thermal_mean_c"],
                                   ((50.0 + 50.4) / 2 + (52.0 + 52.6) / 2) / 2)
            self.assertEqual(w["mark_snapshot_s"], [0.3, 0.3])

    def test_600_s_window_is_rejected_by_this_registrations_bound(self):
        # #60's bound would accept a 600 s window; this registration's does
        # not. That is why #60's analyzer cannot be reused unchanged.
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), window_s=600.0)
            self.assertFalse(w["integrity"]["window_length_ok"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertTrue(s6e.WINDOW_BOUNDS_S[0] <= w["window_s"]
                            <= s6e.WINDOW_BOUNDS_S[1])

    def test_incomplete_mark_snapshot_invalidates_the_window(self):
        # The tenth check: a window whose snapshot is incomplete contributes
        # no power, so a covariate is never silently absent.
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), start_thermal={})
            self.assertFalse(w["integrity"]["mark_snapshot_complete"])
            self.assertFalse(w["integrity"]["valid"])
            self.assertTrue(w["integrity"]["coverage_ok"])  # power itself fine

    def test_missing_network_counters_invalidate_the_window(self):
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), net=False)
            self.assertFalse(w["integrity"]["mark_snapshot_complete"])
            self.assertFalse(w["integrity"]["valid"])

    def test_out_of_order_snapshots_are_incomplete_not_a_crash(self):
        # residency.delta raises when b does not follow a; the analyzer
        # reports the window incomplete rather than crashing.
        with tempfile.TemporaryDirectory() as d:
            w = self.make(Path(d), end_snap_before_start=True)
            self.assertIsNone(w["covariates"])
            self.assertFalse(w["integrity"]["mark_snapshot_complete"])
            self.assertFalse(w["integrity"]["valid"])


class HelperTest(unittest.TestCase):
    def test_net_bytes_excludes_loopback(self):
        # Interpretation 2: `lo` is not the link. Here it carried 5 MB, which
        # would fail P8 on its own; the link carried 500 / 700 bytes.
        n = dsa.net_bytes({"net": NET_START}, {"net": NET_END})
        self.assertEqual(n["ifaces"], ["wlan0"])
        self.assertEqual(n["rx_bytes"], 500)
        self.assertEqual(n["tx_bytes"], 700)

    def test_net_bytes_none_without_a_link(self):
        self.assertIsNone(dsa.net_bytes({"net": {"lo": NET_START["lo"]}},
                                        {"net": {"lo": NET_END["lo"]}}))

    def test_thermal_uses_zones_present_at_both_marks(self):
        t = dsa.thermal_mean_c({"thermal_mc": {"a": 50000, "b": 60000}},
                               {"thermal_mc": {"a": 52000}})
        self.assertAlmostEqual(t, 51.0)
        self.assertIsNone(dsa.thermal_mean_c({"thermal_mc": {"a": 1}},
                                             {"thermal_mc": {"b": 1}}))

    def test_excursions_are_runs_of_crc_valid_packets(self):
        # Interpretation 5: duty is the fraction of CRC-valid packets >= 4 W.
        ws = [3.0, 4.1, 4.2, 3.0, 4.5, None, 3.0]
        pkts = [{"ns": i * NS, "w": w, "vs": []} for i, w in enumerate(ws)]
        e = dsa.excursions(pkts, 0, 10 * NS)
        self.assertEqual(e["packets"], 6)            # the CRC-bad one excluded
        self.assertEqual(len(e["events"]), 2)
        self.assertEqual(e["events"][0]["packets"], 2)
        self.assertAlmostEqual(e["events"][0]["peak_w"], 4.2)
        self.assertAlmostEqual(e["events"][0]["duration_s"], 1.0)
        self.assertAlmostEqual(e["duty"], 3 / 6)
        self.assertAlmostEqual(e["ge_3_5_frac"], 3 / 6)

    def test_empty_window_has_no_duty(self):
        e = dsa.excursions([], 0, NS)
        self.assertIsNone(e["duty"])
        self.assertEqual(e["events"], [])


def stub(block, pos, arm, power, u=0.004, valid=True, khz=1_500_000,
         ddr=1.0, temp=50.0, net=(100_000, 100_000), duty=0.010,
         snap_s=(0.3, 0.3)):
    """A window record as `window` writes one, for report-level rules."""
    return {"block": block, "position": pos, "arm": arm,
            "mean_power_w": power, "u_w": u, "v_ge_frac": 1.0,
            "window_s": 240.0, "integrity": {"valid": valid},
            "mark_snapshot_s": list(snap_s),
            "covariates": {"a72_mean_khz": khz}, "ddr_top_share": ddr,
            "thermal_mean_c": temp,
            "net": (None if net is None else
                    {"rx_bytes": net[0], "tx_bytes": net[1],
                     "ifaces": ["wlan0"]}),
            "excursions": {"duty": duty}}


def session(n_blocks=6, a=(3.3080, 3.3084), b=(3.2700, 3.2702)):
    """n A/B/B/A blocks: A0 at positions 1 and 4, C1000 at 2 and 3."""
    ws = []
    for k in range(1, n_blocks + 1):
        ws += [stub(k, 1, "A0", a[0]), stub(k, 2, "C1000", b[0]),
               stub(k, 3, "C1000", b[1]), stub(k, 4, "A0", a[1])]
    return ws


def replace(ws, block, pos, **kw):
    """The session with one window rebuilt with different fields."""
    out = []
    for w in ws:
        if w["block"] == block and w["position"] == pos:
            w = stub(block, pos, kw.pop("arm", w["arm"]),
                     kw.pop("power", w["mean_power_w"]), **kw)
        out.append(w)
    return out


class ReportTest(unittest.TestCase):
    def run_report(self, windows):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            paths = []
            for i, w in enumerate(windows):
                p = tmp / f"w{i}.json"
                p.write_text(json.dumps(w))
                paths.append(str(p))
            out = tmp / "report.json"
            dsa.report(type("A", (), {"windows": paths, "out": str(out)}))
            return json.loads(out.read_text())

    def test_clean_session_lowers_the_floor(self):
        r = self.run_report(session())
        res = r["resolution"]
        self.assertEqual(res["n_blocks"], 6)
        # d_b = mean(A0) - mean(C1000): positive when A0 draws more.
        self.assertAlmostEqual(res["mean_d_b_w"], 0.0381, places=6)
        self.assertAlmostEqual(res["u_block_w"], 0.0004, places=9)
        self.assertAlmostEqual(res["budget_w"], 0.008, places=9)
        self.assertAlmostEqual(res["floor_w"], 0.008, places=9)
        for p, v in r["predictions"].items():
            self.assertEqual(v, "PASS", p)
        self.assertEqual(r["floor_lowered"], "yes")
        self.assertAlmostEqual(r["standing_floor_w"], 0.008, places=9)
        self.assertTrue(r["question_answered"])

    def test_u_block_takes_the_max_over_both_arms(self):
        # A0's pair brackets the block (positions 1 and 4); here it drifts
        # 20 mW while C1000's adjacent pair drifts 0.2 mW. A C1000-only
        # u_block — the drafted defect — would have read 0.2 mW.
        r = self.run_report(session(a=(3.3080, 3.3280)))
        res = r["resolution"]
        self.assertAlmostEqual(res["u_block_w"], 0.020, places=9)
        c1000_only = max(b["pair_diff_w"]["C1000"]
                         for b in r["blocks"].values() if b["valid"])
        self.assertAlmostEqual(c1000_only, 0.0002, places=9)
        self.assertEqual(r["predictions"]["P3_drift_slow_vs_block"], "FAIL")

    def test_floor_at_or_above_27_3_mW_reads_no_even_when_p4_passes(self):
        # Interpretation 1. Identical blocks make the scatter term 0, so P4
        # passes; but u_block = 30 mW puts the measured floor above #60's.
        r = self.run_report(session(a=(3.3080, 3.3380)))
        self.assertEqual(r["predictions"]["P4_beats_60_floor"], "PASS")
        self.assertGreaterEqual(r["resolution"]["floor_w"], dsa.P4_HARD_W)
        self.assertEqual(r["floor_lowered"], "no")
        self.assertEqual(r["standing_floor_w"], dsa.P4_HARD_W)

    def test_partial_when_the_floor_beats_27_3_but_p4_misses(self):
        # Blocks scatter so the SD term lands between 15.8 and 27.3 mW.
        ws = []
        for k, d_extra in enumerate((0.0, 0.02, -0.02, 0.025, -0.025, 0.0), 1):
            ws += [stub(k, 1, "A0", 3.3080 + d_extra),
                   stub(k, 2, "C1000", 3.2700), stub(k, 3, "C1000", 3.2700),
                   stub(k, 4, "A0", 3.3080 + d_extra)]
        r = self.run_report(ws)
        scatter = r["resolution"]["scatter_term_w"]
        self.assertGreater(scatter, dsa.P4_PRECOMMITTED_W)
        self.assertLess(scatter, dsa.P4_HARD_W)
        self.assertEqual(r["predictions"]["P4_beats_60_floor"], "FAIL")
        self.assertEqual(r["predictions"]["P4_hard_beats_27_3_mW"], "PASS")
        self.assertEqual(r["floor_lowered"], "partial")

    def test_scatter_term_uses_the_sample_sd(self):
        # Interpretation 7: n - 1, the convention behind #60's 19.4 mW.
        ws = []
        for k in range(1, 7):
            c = 3.2700 + 0.001 * k
            ws += [stub(k, 1, "A0", 3.3080), stub(k, 2, "C1000", c),
                   stub(k, 3, "C1000", c), stub(k, 4, "A0", 3.3080)]
        r = self.run_report(ws)
        d = [3.3080 - (3.2700 + 0.001 * k) for k in range(1, 7)]
        self.assertAlmostEqual(r["resolution"]["scatter_term_w"],
                               2 * statistics.stdev(d) / math.sqrt(6),
                               places=12)

    def test_below_three_blocks_drops_the_scatter_term(self):
        r = self.run_report(session(n_blocks=2))
        res = r["resolution"]
        self.assertFalse(res["scatter_term_defined"])
        self.assertIsNone(res["scatter_term_w"])
        self.assertEqual(r["floor_lowered"], "not_resolved")
        self.assertEqual(r["predictions"]["P1_windows_valid"], "FAIL")
        self.assertFalse(r["question_answered"])

    def test_displaced_schedule_invalidates_the_block(self):
        # A re-run that swaps the A/B/B/A order invalidates the block rather
        # than being worked around; every window stays individually valid.
        ws = replace(session(), 1, 1, arm="C1000")
        ws = replace(ws, 1, 2, arm="A0")
        r = self.run_report(ws)
        self.assertFalse(r["blocks"]["1"]["schedule_ok"])
        self.assertFalse(r["blocks"]["1"]["valid"])
        self.assertEqual(r["resolution"]["n_blocks"], 5)

    def test_two_windows_for_one_position_invalidate_the_block(self):
        # A failed attempt and its re-run passed together: neither may be
        # kept silently, since that would choose a window after seeing it.
        ws = session() + [stub(4, 2, "C1000", 3.2990)]
        r = self.run_report(ws)
        self.assertEqual(r["blocks"]["4"]["duplicate_positions"], [2])
        self.assertFalse(r["blocks"]["4"]["valid"])
        self.assertEqual(r["resolution"]["n_blocks"], 5)

    def test_invalid_window_invalidates_its_block_and_fails_p1(self):
        ws = replace(session(), 3, 2, valid=False)
        r = self.run_report(ws)
        self.assertFalse(r["blocks"]["3"]["valid"])
        self.assertEqual(r["resolution"]["n_blocks"], 5)
        self.assertEqual(r["predictions"]["P1_windows_valid"], "FAIL")

    def test_p5_requires_the_band_and_resolution(self):
        r = self.run_report(session(a=(3.2700, 3.2700),
                                    b=(3.2700, 3.2700)))
        self.assertEqual(r["predictions"]["P5_60_saving_reproduces"], "FAIL")

    def test_covariate_stability_predictions_fail_on_their_thresholds(self):
        ws = replace(session(), 1, 4, khz=1_700_000)        # A72 +13 %
        ws = replace(ws, 2, 1, ddr=0.99)                    # DDR below 99.9 %
        ws = replace(ws, 3, 3, temp=51.5)                   # +1.5 C in pair
        ws = replace(ws, 4, 1, net=(2_000_000, 0))          # 2 MB in-window
        ws = replace(ws, 5, 2, duty=0.020)                  # +1.0 pp in pair
        p = self.run_report(ws)["predictions"]
        for name in ("P6_governors_stable", "P7_thermal_stable",
                     "P8_wifi_quiet", "P9_excursions_stable"):
            self.assertEqual(p[name], "FAIL", name)

    def test_slow_mark_fails_p2b(self):
        ws = replace(session(), 1, 1, snap_s=(1.4, 0.3))
        self.assertEqual(self.run_report(ws)["predictions"]["P2b_mark_cheap"],
                         "FAIL")

    def test_missing_covariate_evidence_leaves_the_question_unanswered(self):
        ws = replace(session(), 2, 2, temp=None)
        r = self.run_report(ws)
        self.assertEqual(r["predictions"]["P7_thermal_stable"], "FAIL")
        self.assertFalse(r["question_answered"])


class RegisteredConstantsTest(unittest.TestCase):
    def test_60s_machinery_is_reused_by_import_not_restated(self):
        for name in ("GAP_S", "MIN_COVERAGE", "MAX_CRC_BAD_FRAC",
                     "MAX_OFFSET_UNC_S", "MAX_OFFSET_SPREAD_S",
                     "RAIL_MIN_V", "RAIL_MIN_FRAC"):
            self.assertFalse(hasattr(dsa, name),
                             f"{name} must come from fnb58_energy_analyze")

    def test_registered_values(self):
        self.assertEqual(dsa.WINDOW_BOUNDS_S, (230.0, 270.0))
        self.assertEqual(dsa.SCHEDULE, ("A0", "C1000", "C1000", "A0"))
        self.assertEqual(dsa.P5_BAND_W, (0.0110, 0.0656))
        # P4's pre-committed threshold is #60's SD of 19.4 mW at six blocks.
        self.assertAlmostEqual(dsa.P4_PRECOMMITTED_W,
                               2 * 0.0194 / math.sqrt(6), places=4)


if __name__ == "__main__":
    unittest.main()
