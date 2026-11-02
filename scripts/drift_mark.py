#!/usr/bin/env python3
"""Instrumented mark for the #67 drift session (docs/preregistration-drift.md).

One ssh round trip records, in this order:
1. the mark's UTC and CLOCK_MONOTONIC timestamps FIRST, so the window
   boundary is fixed before any read below can perturb anything;
2. cpufreq and devfreq snapshots, as #60's mark (kws_stage5_board.sh mark);
3. every thermal zone's temperature, in millidegrees C;
4. network counters for every interface, plus the wireless link where
   present;
5. a full residency.py snapshot, so the covariate delta between a window's
   two marks spans exactly the power window;
then the snapshot's own duration, which P2b bounds at <= 1.0 s. Because the
timestamps come first, that work falls inside the window at the start mark
and outside it at the end mark, as registered.

`iw` is not installed on this board, and is not installed for a measured
session (that would add a package to the device under test), so the registered
"iw dev <if> link signal where available" is read from /proc/net/wireless
instead: the same link quality and signal level, with no extra package. It is
descriptive only; P8 uses the byte counters.

An interface is recorded only when all four of its counters read as
integers, so the analyzer never subtracts a missing counter.

Appends the full record to --out as one JSON line and prints a compact
summary, so the session log does not carry the residency snapshot. The
record schema is the one scripts/drift_session_analyze.py consumes.

  drift_mark.py --out MARKS.jsonl [--root /] LABEL
"""
import argparse
import json
import time
from pathlib import Path

import residency

NET_FIELDS = ("rx_bytes", "tx_bytes", "rx_packets", "tx_packets")


def utc_stamp(t):
    """One wall-clock reading as the mark format #60's analyzer parses."""
    return "%s.%03dZ" % (time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)),
                         int(t * 1000) % 1000)


def frequencies(root):
    """cpufreq per policy and devfreq per device, as #60's mark records."""
    freq = {}
    for pol in sorted(Path(root, "sys/devices/system/cpu/cpufreq").glob("policy*")):
        freq[pol.name] = {
            "cur_khz": (residency.read(pol / "scaling_cur_freq") or "").strip(),
            "governor": (residency.read(pol / "scaling_governor") or "").strip(),
            "cpus": (residency.read(pol / "affected_cpus") or "").strip()}
    dev = {}
    for cur in sorted(Path(root, "sys/class/devfreq").glob("*/cur_freq")):
        dev[cur.parent.name] = (residency.read(cur) or "").strip()
    return freq, dev


def thermal(root):
    """{zone directory: millidegrees C}, plus each zone's type."""
    temps, types = {}, {}
    for zone in sorted(Path(root, "sys/class/thermal").glob("thermal_zone*")):
        t = residency.read_int(zone / "temp")
        if t is not None:
            temps[zone.name] = t
            types[zone.name] = (residency.read(zone / "type") or "").strip()
    return temps, types


def network(root):
    """{iface: four counters}, only for interfaces whose counters all read."""
    out = {}
    for iface in sorted(Path(root, "sys/class/net").glob("*")):
        vals = {f: residency.read_int(iface / "statistics" / f)
                for f in NET_FIELDS}
        if all(isinstance(v, int) for v in vals.values()):
            out[iface.name] = vals
    return out


def parse_wireless(text):
    """/proc/net/wireless -> {iface: {status, link, level_dbm, noise_dbm}}.
    Two header lines, then 'iface: status link. level. noise. ...'. None
    when no interface is listed."""
    out = {}
    for line in (text or "").splitlines()[2:]:
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        cols = rest.split()
        if len(cols) < 4:
            continue
        try:
            out[name.strip()] = {"status": cols[0],
                                 "link": float(cols[1].rstrip(".")),
                                 "level_dbm": float(cols[2].rstrip(".")),
                                 "noise_dbm": float(cols[3].rstrip("."))}
        except ValueError:
            continue
    return out or None


def mark(label, root="/"):
    # 1. Timestamps first: the window boundary is fixed before any read.
    # time.monotonic_ns() is the call residency.snapshot() and live_eval.py
    # use, so the mark, the covariate snapshot and the arm's own span (the
    # bracketing check) share one clock by construction, not by platform
    # luck; on Linux it is CLOCK_MONOTONIC, which live_eval.py enforces.
    t_mono = time.monotonic_ns()
    t_wall = time.time()
    rec = {"label": label, "utc": utc_stamp(t_wall),
           "monotonic_s": t_mono / 1e9,
           "monotonic_clock": time.get_clock_info("monotonic").implementation}
    # 2-5. The snapshot, in the registered order.
    rec["cpufreq"], rec["devfreq_hz"] = frequencies(root)
    rec["thermal_mc"], rec["thermal_type"] = thermal(root)
    rec["net"] = network(root)
    rec["wifi_link"] = parse_wireless(
        residency.read(Path(root, "proc/net/wireless")))
    rec["residency"] = residency.snapshot(root)
    rec["snapshot_s"] = (time.monotonic_ns() - t_mono) / 1e9
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="marks JSONL, appended")
    p.add_argument("--root", default="/", help="filesystem root (tests)")
    p.add_argument("label")
    a = p.parse_args()
    rec = mark(a.label, a.root)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({"label": rec["label"], "utc": rec["utc"],
                      "monotonic_s": rec["monotonic_s"],
                      "snapshot_s": round(rec["snapshot_s"], 4),
                      "thermal_zones": len(rec["thermal_mc"]),
                      "ifaces": sorted(rec["net"]),
                      "wifi_link": rec["wifi_link"] is not None}))


if __name__ == "__main__":
    main()
