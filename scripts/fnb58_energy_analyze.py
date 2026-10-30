#!/usr/bin/env python3
"""FNB58 whole-device energy analysis (issue #56): registered rules for the
automated boundary-3 re-measurement (docs/preregistration-fnb58-energy.md).

Inputs per window: a `scripts/fnb58_logger.py` JSONL capture (bench host), the
board's `marks.jsonl` (scripts/kws_stage5_board.sh mark), and host-board clock
offsets (scripts/host_board_clock_offset.py), measured before and after the
window.

Registered rules (fixed by the pre-registration; constants below):
- A packet's power is the mean v*a of its (up to 4) CRC-valid samples at its
  shared host timestamp. CRC-bad packets are excluded and counted.
- Energy is the trapezoidal integral over consecutive packets with spacing
  <= GAP_S; a larger spacing contributes no energy and counts as gap time,
  as do uncovered window edges. Mean power = energy / covered time; window
  energy = mean power x window length (gaps enter the budget, never filled
  with data).
- Window [t0, t1] is the board marks' UTC mapped to host time by the median
  measured offset (offset = board - host).
- Relative uncertainty per window = 2*u_offset/T + gap_fraction +
  crc_bad_fraction. Increment uncertainties add worst-case. A difference
  smaller than its uncertainty is "not resolved".

  window --log L --marks M --offsets O --start-mark A --end-mark B
         --run NAME --out W.json
  report --e1 W --e2 W --e3 W --out REPORT.json
"""
import argparse
import calendar
import json
from datetime import datetime
from pathlib import Path

# --- registered constants (docs/preregistration-fnb58-energy.md) ------------
GAP_S = 0.5                 # packet spacing beyond this is a coverage gap
MIN_COVERAGE = 0.99         # validity: covered fraction of the window
MAX_CRC_BAD_FRAC = 0.001    # validity: CRC-bad packets / packets
MAX_OFFSET_UNC_S = 0.5      # validity: each offset measurement's uncertainty
MAX_OFFSET_SPREAD_S = 0.5   # validity: spread across the window's offsets
WINDOW_BOUNDS_S = (1750.0, 2100.0)   # validity: nominal 1800 s mark-to-mark
RAIL_MIN_V = 4.75           # P3 threshold ...
RAIL_MIN_FRAC = 0.99        # ... on this fraction of E2 samples
P1_BOUNDS_W = (2.5, 3.5)    # P1: E1 mean power
P2_MIN_W = 0.1              # P2: pipeline increment E2 - E3
P4_TOL_W = 0.30             # P4: |E1 - Stage 5 E1|
STAGE5 = {"e1_w": 2.978, "e1_u": 0.048, "e2_w": 3.270, "e2_u": 0.064,
          "e3_w": 2.965, "e3_u": 0.052}   # docs/results-kws-stage5.md


def utc_ns(stamp):
    """Board mark UTC ('%Y-%m-%dT%H:%M:%S.%fZ' or without fraction) -> ns."""
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in stamp else "%Y-%m-%dT%H:%M:%SZ"
    dt = datetime.strptime(stamp, fmt)
    # Integer epoch math: float seconds lose ns precision at ~1.7e9 s.
    return calendar.timegm(dt.timetuple()) * 10**9 + dt.microsecond * 1000


def load_packets(log_path):
    """Group a logger capture into per-packet records, in stream order.

    Returns (packets, meta): packets as dicts {ns, w, vmin, v_ok_frac_input}
    with w the mean v*a of the packet's CRC-valid samples and vs the valid
    samples' voltages; CRC-bad packets carry w=None. meta carries the start
    and stop records (stop may be absent on a crashed capture: invalid run).
    """
    packets, meta = [], {}
    cur_ns, cur = None, []
    def flush():
        if cur_ns is None:
            return
        ok = [s for s in cur if s.get("crc_ok")]
        packets.append({
            "ns": cur_ns,
            "w": (sum(s["w"] for s in ok) / len(ok)) if ok else None,
            "vs": [s["v"] for s in ok],
        })
    for line in Path(log_path).read_text().splitlines():
        rec = json.loads(line)
        if rec.get("type") == "meta":
            meta[rec["event"]] = rec
        elif rec.get("type") == "sample":
            if rec["packet_ns"] != cur_ns:
                flush()
                cur_ns, cur = rec["packet_ns"], []
            cur.append(rec)
    flush()
    return packets, meta


def resolve_offset(offset_records):
    """Median offset (board - host, s), worst uncertainty, and spread.

    No probe records means the window cannot be mapped to host time: a
    sentinel is returned and the window reports invalid — never a crash.
    """
    if not offset_records:
        return {"offset_s": None, "uncertainty_s": None, "spread_s": None,
                "n": 0}
    offs = sorted(r["offset_s"] for r in offset_records)
    n = len(offs)
    median = offs[n // 2] if n % 2 else (offs[n // 2 - 1] + offs[n // 2]) / 2
    return {"offset_s": median,
            "uncertainty_s": max(r["uncertainty_s"] for r in offset_records),
            "spread_s": offs[-1] - offs[0], "n": n}


def integrate(packets, t0_ns, t1_ns):
    """Trapezoidal energy over CRC-valid packets clipped to [t0, t1].

    Gap accounting per the registered rule: spacing > GAP_S and uncovered
    edges contribute gap time. A CRC-bad packet is excluded and counted (its
    fraction is its own additive budget term); the interval it leaves is
    integrated normally when its valid neighbours are still within GAP_S.
    Returns energy over covered time, covered/gap seconds, and voltage stats.
    """
    pts = [(p["ns"], p["w"], p["vs"]) for p in packets
           if t0_ns <= p["ns"] <= t1_ns]
    crc_bad = sum(1 for p in packets
                  if t0_ns <= p["ns"] <= t1_ns and p["w"] is None)
    pts = [(ns, w, vs) for ns, w, vs in pts if w is not None]
    T = (t1_ns - t0_ns) / 1e9
    if len(pts) < 2:
        return {"energy_j": 0.0, "covered_s": 0.0, "gap_s": T,
                "packets": len(pts), "crc_bad_packets": crc_bad,
                "samples": 0, "v_min": None, "v_ge_frac": None}
    energy = covered = 0.0
    vs_all = [v for _, _, vs in pts for v in vs]
    for (ans, aw, _), (bns, bw, _) in zip(pts, pts[1:]):
        dt = (bns - ans) / 1e9
        if dt <= GAP_S:
            energy += 0.5 * (aw + bw) * dt
            covered += dt
    edge_gap = (pts[0][0] - t0_ns) / 1e9 + (t1_ns - pts[-1][0]) / 1e9
    gap = max(0.0, T - covered)
    return {"energy_j": energy, "covered_s": covered, "gap_s": gap,
            "edge_gap_s": edge_gap, "packets": len(pts),
            "crc_bad_packets": crc_bad, "samples": len(vs_all),
            "v_min": min(vs_all),
            "v_ge_frac": sum(1 for v in vs_all if v >= RAIL_MIN_V) / len(vs_all)}


def window(args):
    packets, meta = load_packets(args.log)
    marks = {}
    for line in Path(args.marks).read_text().splitlines():
        rec = json.loads(line)
        marks[rec["label"]] = rec
    offsets = json.loads(Path(args.offsets).read_text())
    off = resolve_offset(offsets)

    marks_present = args.start_mark in marks and args.end_mark in marks
    if marks_present and off["offset_s"] is not None:
        t0 = utc_ns(marks[args.start_mark]["utc"]) - int(off["offset_s"] * 1e9)
        t1 = utc_ns(marks[args.end_mark]["utc"]) - int(off["offset_s"] * 1e9)
        T = (t1 - t0) / 1e9
        integ = integrate(packets, t0, t1)
    else:
        # A missing mark is an invalid window, reported as such — never a crash.
        T = 0.0
        integ = {"energy_j": 0.0, "covered_s": 0.0, "gap_s": 0.0,
                 "edge_gap_s": 0.0, "packets": 0, "crc_bad_packets": 0,
                 "samples": 0, "v_min": None, "v_ge_frac": None}

    coverage = integ["covered_s"] / T if T > 0 else 0.0
    crc_frac = (integ["crc_bad_packets"] /
                (integ["packets"] + integ["crc_bad_packets"])
                if integ["packets"] + integ["crc_bad_packets"] else 1.0)
    mean_w = integ["energy_j"] / integ["covered_s"] if integ["covered_s"] else None
    rel_u = (2 * off["uncertainty_s"]) / T + (1 - coverage) + crc_frac if T > 0 else None

    checks = {
        "marks_present": marks_present,
        "stop_record_present": "stop" in meta,
        "window_length_ok": WINDOW_BOUNDS_S[0] <= T <= WINDOW_BOUNDS_S[1],
        "coverage_ok": coverage >= MIN_COVERAGE,
        "crc_ok": crc_frac <= MAX_CRC_BAD_FRAC,
        "offset_unc_ok": (off["uncertainty_s"] is not None
                          and off["uncertainty_s"] <= MAX_OFFSET_UNC_S),
        "offset_spread_ok": (off["spread_s"] is not None
                             and off["spread_s"] <= MAX_OFFSET_SPREAD_S),
        # The registration requires probes bracketing the window: one lone
        # probe has spread 0.0 and must not pass validity.
        "offset_both_probes_ok": off["n"] >= 2,
    }
    out = {"run": args.run, "start_mark": args.start_mark,
           "end_mark": args.end_mark, "window_s": T, "offset": off,
           "coverage": coverage, "crc_bad_fraction": crc_frac,
           "mean_power_w": mean_w,
           "energy_wh": (mean_w * T / 3600.0) if mean_w is not None else None,
           "rel_uncertainty": rel_u,
           "u_w": (mean_w * rel_u) if mean_w is not None else None,
           "v_min": integ["v_min"], "v_ge_frac": integ["v_ge_frac"],
           "samples": integ["samples"], "packets": integ["packets"],
           "crc_bad_packets": integ["crc_bad_packets"],
           "integrity": {**checks, "valid": all(checks.values())},
           "labels": {"mean_power_w": "boundary 3, whole-device at the board "
                      "DC input as wired; host-integrated from FNB58 samples",
                      "energy_wh": "mean power x window length; gaps are "
                      "budget, never filled"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in
                      ("run", "mean_power_w", "coverage", "rel_uncertainty")}
                     | {"valid": out["integrity"]["valid"]}))


def increment(a, b):
    # An invalid window carries mean_power_w/u_w None: the increment is then
    # undecidable, reported unresolved — never a crash.
    if None in (a["mean_power_w"], b["mean_power_w"], a["u_w"], b["u_w"]):
        return {"delta_w": None, "u_w": None, "resolved": False}
    d = a["mean_power_w"] - b["mean_power_w"]
    u = a["u_w"] + b["u_w"]
    return {"delta_w": d, "u_w": u, "resolved": abs(d) > u}


def report(args):
    w = {k: json.loads(Path(getattr(args, k)).read_text())
         for k in ("e1", "e2", "e3")}
    all_valid = all(x["integrity"]["valid"] for x in w.values())
    inc = {"e2_minus_e3": increment(w["e2"], w["e3"]),
           "e3_minus_e1": increment(w["e3"], w["e1"]),
           "e2_minus_e1": increment(w["e2"], w["e1"])}
    # Missing evidence (an invalid window's None mean power) fails the
    # prediction, per the registered "evidence missing = FAIL" convention.
    e1w = w["e1"]["mean_power_w"]
    p1 = e1w is not None and P1_BOUNDS_W[0] <= e1w <= P1_BOUNDS_W[1]
    p2 = (inc["e2_minus_e3"]["delta_w"] is not None
          and inc["e2_minus_e3"]["delta_w"] >= P2_MIN_W
          and inc["e2_minus_e3"]["resolved"])
    p3 = w["e2"]["v_ge_frac"] is not None and w["e2"]["v_ge_frac"] >= RAIL_MIN_FRAC
    p4 = e1w is not None and abs(e1w - STAGE5["e1_w"]) <= P4_TOL_W
    p5 = all(x["coverage"] >= MIN_COVERAGE
             and x["crc_bad_fraction"] <= MAX_CRC_BAD_FRAC for x in w.values())
    preds = {"P1_idle_in_band": "PASS" if p1 else "FAIL",
             "P2_pipeline_resolved": "PASS" if p2 else "FAIL",
             "P3_rail_held": "PASS" if p3 else "FAIL",
             "P4_cross_instrument": "PASS" if p4 else "FAIL",
             "P5_sampling_health": "PASS" if p5 else "FAIL"}
    out = {"windows": w, "increments": inc, "predictions": preds,
           "stage5_reference": STAGE5, "all_runs_valid": all_valid,
           # Registered: answered iff every window is valid AND P1-P5 each
           # resolve. Validity alone would call a run with a FAILED prediction
           # answered.
           "question_answered": all_valid and p1 and p2 and p3 and p4 and p5,
           "method_adopted": all_valid and p1 and p2 and p5,
           "instrument_consistent": p4,
           "labels": {"increments": "derived; worst-case summed "
                      "uncertainties; smaller than u = not resolved"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"all_runs_valid": all_valid, **preds,
                      "method_adopted": out["method_adopted"]}))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    wp = sub.add_parser("window")
    for flag in ("--log", "--marks", "--offsets", "--start-mark",
                 "--end-mark", "--run", "--out"):
        wp.add_argument(flag, required=True)
    wp.set_defaults(func=window)
    rp = sub.add_parser("report")
    for flag in ("--e1", "--e2", "--e3", "--out"):
        rp.add_argument(flag, required=True)
    rp.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
