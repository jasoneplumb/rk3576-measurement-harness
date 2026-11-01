"""Instrumented mark for the #67 drift session: the record it writes, the
registered read order, and — the part that matters most — that two real marks
are consumed by drift_session_analyze without loss, so the tenth validity
check cannot fail on a schema mismatch between writer and analyzer.

A fake filesystem root stands in for /sys and /proc; no board needed.
"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

import drift_correlate as dc
import drift_mark as dm
import drift_session_analyze as dsa
import residency

WIRELESS = """Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE
 face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22
 wlan0: 0000   60.  -50.  -256        0      0      0      0      0        0
"""


def put(root, rel, text):
    p = Path(root, rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def fake_root(root, temp_mc=50000, rx=1000, tx=2000, lo_rx=0, intr=100,
              ddr_ms=241000):
    """A minimal /sys and /proc: one CPU policy, the DDR devfreq, two thermal
    zones, wlan0 + lo + an interface whose counters cannot be read."""
    pol = "sys/devices/system/cpu/cpufreq/policy4"
    put(root, f"{pol}/scaling_cur_freq", "2208000\n")
    put(root, f"{pol}/scaling_governor", "ondemand\n")
    put(root, f"{pol}/affected_cpus", "4 5 6 7\n")
    put(root, f"{pol}/related_cpus", "4 5 6 7\n")
    put(root, f"{pol}/stats/time_in_state", "408000 50\n2208000 300\n")
    put(root, f"{pol}/stats/total_trans", "10\n")
    put(root, "sys/class/devfreq/dmc/cur_freq", "1320000000\n")
    put(root, "sys/class/devfreq/dmc/governor", "dmc_ondemand\n")
    put(root, "sys/class/devfreq/dmc/trans_stat",
        "     From  :   To\n"
        "           :1320000000  time(ms)\n"
        f"*1320000000:         0  {ddr_ms}\n"
        "Total transition : 0\n")
    for i, t in enumerate((temp_mc, temp_mc + 2000)):
        put(root, f"sys/class/thermal/thermal_zone{i}/temp", f"{t}\n")
        put(root, f"sys/class/thermal/thermal_zone{i}/type", f"zone{i}-thermal\n")
    for iface, r, t in (("wlan0", rx, tx), ("lo", lo_rx, lo_rx)):
        for f, v in (("rx_bytes", r), ("tx_bytes", t),
                     ("rx_packets", 1), ("tx_packets", 1)):
            put(root, f"sys/class/net/{iface}/statistics/{f}", f"{v}\n")
    # A third interface with a missing counter must be left out entirely.
    put(root, "sys/class/net/end0/statistics/rx_bytes", "5\n")
    put(root, "proc/net/wireless", WIRELESS)
    put(root, "proc/stat", f"cpu 1 2 3 4 5 6 7 8\nintr {intr} 0 0\n"
                           f"ctxt {intr * 2}\nprocesses 7\n")


class MarkRecordTest(unittest.TestCase):
    def test_record_carries_every_registered_part(self):
        with tempfile.TemporaryDirectory() as d:
            fake_root(d)
            rec = dm.mark("drift_b1_w1_A0_start", d)
            self.assertEqual(rec["label"], "drift_b1_w1_A0_start")
            self.assertRegex(rec["utc"],
                             r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
            self.assertEqual(rec["cpufreq"]["policy4"]["governor"], "ondemand")
            self.assertEqual(rec["devfreq_hz"], {"dmc": "1320000000"})
            self.assertEqual(rec["thermal_mc"], {"thermal_zone0": 50000,
                                                 "thermal_zone1": 52000})
            self.assertEqual(rec["thermal_type"]["thermal_zone0"],
                             "zone0-thermal")
            self.assertEqual(rec["wifi_link"]["wlan0"]["level_dbm"], -50.0)
            self.assertIsInstance(rec["residency"], dict)
            self.assertGreaterEqual(rec["snapshot_s"], 0.0)

    def test_interface_with_an_unreadable_counter_is_left_out(self):
        # The analyzer subtracts counters; a None would crash it.
        with tempfile.TemporaryDirectory() as d:
            fake_root(d)
            self.assertEqual(sorted(dm.mark("x", d)["net"]), ["lo", "wlan0"])

    def test_timestamps_are_taken_before_the_snapshot(self):
        # The registered order: the boundary is fixed first, so the
        # residency snapshot's own clock reading can only follow it.
        with tempfile.TemporaryDirectory() as d:
            fake_root(d)
            rec = dm.mark("x", d)
            self.assertLessEqual(rec["monotonic_s"] * 1e9,
                                 rec["residency"]["monotonic_ns"])

    def test_wireless_parse(self):
        w = dm.parse_wireless(WIRELESS)
        self.assertEqual(w, {"wlan0": {"status": "0000", "link": 60.0,
                                       "level_dbm": -50.0,
                                       "noise_dbm": -256.0}})
        self.assertIsNone(dm.parse_wireless(WIRELESS.splitlines()[0]))
        self.assertIsNone(dm.parse_wireless(None))

    def test_cli_appends_a_line_and_prints_a_compact_summary(self):
        with tempfile.TemporaryDirectory() as d:
            fake_root(d)
            out = Path(d, "evid", "marks.jsonl")
            for label in ("a", "b"):
                sys.argv = ["drift_mark.py", "--out", str(out),
                            "--root", d, label]
                dm.main()
            lines = out.read_text().splitlines()
            self.assertEqual([json.loads(x)["label"] for x in lines],
                             ["a", "b"])


class WriterAnalyzerContractTest(unittest.TestCase):
    """Two real marks, as the session would take them, consumed by the
    analyzer's own functions. A schema mismatch here would make every
    window of the measured session fail the tenth validity check."""

    def test_two_marks_feed_the_analyzer(self):
        with tempfile.TemporaryDirectory() as d:
            fake_root(d, temp_mc=50000, rx=1000, tx=2000, lo_rx=0, intr=100)
            start = dm.mark("drift_b1_w1_A0_start", d)
            time.sleep(0.01)
            fake_root(d, temp_mc=50600, rx=4000, tx=9000,
                      lo_rx=9_000_000, intr=900, ddr_ms=481000)
            end = dm.mark("drift_b1_w1_A0_end", d)

            self.assertTrue(dsa.mark_structurally_complete(start))
            self.assertTrue(dsa.mark_structurally_complete(end))
            net = dsa.net_bytes(start, end)
            self.assertEqual(net["ifaces"], ["wlan0"])   # lo excluded
            self.assertEqual((net["rx_bytes"], net["tx_bytes"]), (3000, 7000))
            self.assertAlmostEqual(dsa.thermal_mean_c(start, end),
                                   ((50.0 + 50.6) / 2 + (52.0 + 52.6) / 2) / 2)
            delta = residency.delta(start["residency"], end["residency"])
            cov = dc.covariates(delta, {"ge_4_0_frac": 0.01,
                                        "ge_3_5_frac": 0.1})
            self.assertEqual(cov["irq_total_per_s"],
                             800 / delta["elapsed_s"])
            # P6's DDR clause: one operating point for the whole interval.
            self.assertEqual(dsa.top_share(delta["devfreq"]["dmc"]["hz"]), 1.0)


if __name__ == "__main__":
    unittest.main()
