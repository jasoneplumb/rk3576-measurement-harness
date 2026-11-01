#!/usr/bin/env python3
"""Drift session analysis (issue #67): registered rules for the blocked
boundary-3 repeatability session (docs/preregistration-drift.md).

Per-window power is #60's registered machinery, reused **by import** — the
same way #60's analyzer imported #56's: packet power, the 0.5 s gap rule,
trapezoidal integration, offset resolution, mark mapping, the 4.75 V rail
statistic, bracketing, and the per-window budget 2*u_offset/T + gap fraction
+ CRC-bad fraction. It does NOT run #60's analyzer unchanged: that script's
WINDOW_BOUNDS_S = [580, 660] s would reject every 240 s window.

The per-window covariates are `drift_correlate.covariates()`, reused
unchanged, over `residency.delta()` of the two instrumented marks' snapshots.
The covariate interval is therefore exactly the power window, not a run that
merely contains it (#60's covariates overlapped its windows by 83 %).

New here, and part of this registration (constants below):
- the [230, 270] s window bound;
- a tenth validity check: both instrumented marks returned a complete
  snapshot — thermal zones, network counters and a residency snapshot from
  which covariates could be computed — so a covariate is never silently
  absent for a window that still contributes power;
- the A/B/B/A schedule, block validity, the block difference d_b, and
  u_block, the maximum over valid blocks AND over both arms;
- the resolution rule max(u_a + u_b, 2*SD(d_b)/sqrt(n_blocks), u_block),
  falling back to max(u_a + u_b, u_block) below three valid blocks;
- the predictions P1-P9 and the closing rules.

Interpretations the registered text leaves open, fixed here before any window
and each named so a reader can see it:
1. floor_lowered precedence. A measured floor at or above 27.3 mW reads `no`
   even when P4's scatter term passes: `no` is defined on the measured floor,
   and a `yes` there would claim a floor that did not drop.
2. P8 counts non-loopback interfaces only; `lo` is not "the link".
3. P8's 1.0 MB is 1,000,000 bytes.
4. A window's thermal state is the mean, over zones present at both marks,
   of the two marks' readings.
5. P9's excursion duty is the fraction of CRC-valid packets at or above
   4.0 W: the per-packet basis of #60's 2.35 % / 0.99 % figures that P9's
   threshold cites.
6. u_a + u_b for a comparison of arm means is the worst per-window budget of
   each arm over the valid blocks, as #60 aggregated.
7. SD(d_b) is the sample SD (n - 1), the convention that reproduces #60's
   19.4 mW.
8. P6's DDR clause and P8 are judged over every valid window; P6's A72
   clause, P7 and P9 over each arm's pair within each valid block.

Nothing in this file may change after the first measured window.

The instrumented mark record, one JSON line per mark (written by the board
tooling):
  {"label", "utc", "monotonic_s",        timestamps, taken first
   "cpufreq", "devfreq_hz",              as #60's mark
   "thermal_mc": {zone: millidegrees C}, every thermal_zone*/temp
   "net": {iface: {"rx_bytes", "tx_bytes", "rx_packets", "tx_packets"}},
   "wifi_link": {...} or null,           where available
   "residency": residency.snapshot(),
   "snapshot_s": seconds}                the snapshot's own duration (P2b)

  window --log L --marks M --offsets O --start-mark A --end-mark B
         --block N --position P --arm NAME --bracket F [F] --out W.json
  report --windows W.json [W.json ...] --out REPORT.json
"""
import argparse
import json
import math
import statistics
from pathlib import Path

import drift_correlate as dc
import fnb58_energy_analyze as fea
import fnb58_stage6_energy_analyze as s6e
import residency

# --- registered constants (docs/preregistration-drift.md) ------------------
WINDOW_BOUNDS_S = (230.0, 270.0)    # validity: nominal 240 s mark-to-mark
SCHEDULE = ("A0", "C1000", "C1000", "A0")   # positions 1-4 of every block
ARM_A, ARM_B = "A0", "C1000"        # d_b = mean(ARM_A) - mean(ARM_B)
MIN_BLOCKS = 3                      # below this the scatter term is undefined
TAIL_W = 4.0                        # P9: excursion threshold, packet power
SHOULDER_W = 3.5                    # the ge_3_5_frac covariate
P2B_MAX_SNAPSHOT_S = 1.0            # P2b: each mark's snapshot duration
P3_U_BLOCK_MAX_W = 0.0136           # P3: half #60's u_repeat of 27.3 mW
P4_PRECOMMITTED_W = 0.0158          # P4: 2 * 19.4 / sqrt(6)
P4_HARD_W = 0.0273                  # P4 hard / floor_lowered: #60's u_repeat
P5_BAND_W = (0.0110, 0.0656)        # P5: #60's A0 - C1000, 38.3 +/- 27.3 mW
P6_A72_REL_MAX = 0.05               # P6: within-pair A72 mean frequency
P6_DDR_SINGLE_OP_MIN = 0.999        # P6: DDR at one operating point
P7_THERMAL_MAX_C = 1.0              # P7: within-pair thermal state
P8_NET_MAX_BYTES = 1_000_000        # P8: in-window traffic, each direction
P9_DUTY_MAX = 0.005                 # P9: within-pair duty, 0.5 pp
LOOPBACK = ("lo",)


# --- per-window pieces (pure) ----------------------------------------------

def load_marks(path):
    marks = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            marks[rec["label"]] = rec
    return marks


def mark_structurally_complete(rec):
    """Thermal zones, network counters and a residency snapshot all present."""
    snap = rec.get("residency")
    return (bool(rec.get("thermal_mc")) and bool(rec.get("net"))
            and isinstance(snap, dict)
            and isinstance(snap.get("monotonic_ns"), int))


def thermal_mean_c(start, end):
    """Mean over zones present at both marks of the two readings, in C."""
    a, b = start.get("thermal_mc") or {}, end.get("thermal_mc") or {}
    zones = sorted(set(a) & set(b))
    if not zones:
        return None
    return sum((a[z] + b[z]) / 2.0 / 1000.0 for z in zones) / len(zones)


def net_bytes(start, end):
    """In-window bytes per direction over non-loopback interfaces present at
    both marks. None when there is no such interface."""
    a, b = start.get("net") or {}, end.get("net") or {}
    ifaces = sorted(i for i in set(a) & set(b) if i not in LOOPBACK)
    if not ifaces:
        return None
    return {"rx_bytes": sum(b[i]["rx_bytes"] - a[i]["rx_bytes"] for i in ifaces),
            "tx_bytes": sum(b[i]["tx_bytes"] - a[i]["tx_bytes"] for i in ifaces),
            "ifaces": ifaces}


def excursions(packets, t0_ns, t1_ns):
    """Runs of CRC-valid packets at or above TAIL_W inside [t0, t1].

    Events are located in the power stream only: no event is aligned to a
    hop, a burst or an ALSA period (four samples share one host timestamp).
    The duty is computed from the same samples as the power, so it describes
    the shape of the response and is never an exogenous cause.
    """
    pts = [p for p in packets
           if t0_ns <= p["ns"] <= t1_ns and p["w"] is not None]
    runs, run = [], []
    for p in pts:
        if p["w"] >= TAIL_W:
            run.append(p)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    n = len(pts)
    above = sum(len(r) for r in runs)
    return {"events": [{"start_ns": r[0]["ns"],
                        "duration_s": (r[-1]["ns"] - r[0]["ns"]) / 1e9,
                        "peak_w": max(p["w"] for p in r),
                        "packets": len(r)} for r in runs],
            "duty": above / n if n else None,
            "ge_4_0_frac": above / n if n else None,
            "ge_3_5_frac": (sum(1 for p in pts if p["w"] >= SHOULDER_W) / n
                            if n else None),
            "packets": n}


def top_share(table):
    """Largest share in a residency time-in-state table; None when empty."""
    shares = [v.get("share") for v in (table or {}).values()
              if v.get("share") is not None]
    return max(shares) if shares else None


def window(args):
    packets, meta = fea.load_packets(args.log)
    marks = load_marks(args.marks)
    off = fea.resolve_offset(json.loads(Path(args.offsets).read_text()))
    start, end = marks.get(args.start_mark), marks.get(args.end_mark)
    marks_present = start is not None and end is not None

    if marks_present and off["offset_s"] is not None:
        shift = int(off["offset_s"] * 1e9)
        t0 = fea.utc_ns(start["utc"]) - shift
        t1 = fea.utc_ns(end["utc"]) - shift
        T = (t1 - t0) / 1e9
        integ = fea.integrate(packets, t0, t1)
        exc = excursions(packets, t0, t1)
    else:
        # A missing mark is an invalid window, reported as such, never a crash.
        T = 0.0
        integ = {"energy_j": 0.0, "covered_s": 0.0, "gap_s": 0.0,
                 "packets": 0, "crc_bad_packets": 0, "samples": 0,
                 "v_min": None, "v_ge_frac": None}
        exc = excursions([], 0, 0)

    span = s6e.bracket_span(args.bracket)
    bracket_ok = (marks_present and span is not None
                  and span[0] <= start["monotonic_s"] * 1e9
                  and span[1] >= end["monotonic_s"] * 1e9)

    # The tenth check. Structural presence is not enough: the snapshots must
    # actually yield covariates, a thermal state and network traffic, or a
    # covariate would be silently absent for a window that contributes power.
    cov = ddr_top = thermal = net = None
    if (marks_present and mark_structurally_complete(start)
            and mark_structurally_complete(end)):
        try:
            delta = residency.delta(start["residency"], end["residency"])
            cov = dc.covariates(delta, {"ge_4_0_frac": exc["ge_4_0_frac"],
                                        "ge_3_5_frac": exc["ge_3_5_frac"]})
            ddr_top = top_share(delta["devfreq"].get("dmc", {}).get("hz"))
        except (ValueError, KeyError, TypeError, ZeroDivisionError):
            cov = None
        thermal = thermal_mean_c(start, end)
        net = net_bytes(start, end)
    snapshot_complete = (cov is not None and thermal is not None
                         and net is not None)

    coverage = integ["covered_s"] / T if T > 0 else 0.0
    seen = integ["packets"] + integ["crc_bad_packets"]
    crc_frac = integ["crc_bad_packets"] / seen if seen else 1.0
    mean_w = (integ["energy_j"] / integ["covered_s"]
              if integ["covered_s"] else None)
    rel_u = ((2 * off["uncertainty_s"]) / T + (1 - coverage) + crc_frac
             if T > 0 else None)

    checks = {
        "marks_present": marks_present,
        "stop_record_present": "stop" in meta,
        "window_length_ok": WINDOW_BOUNDS_S[0] <= T <= WINDOW_BOUNDS_S[1],
        "coverage_ok": coverage >= fea.MIN_COVERAGE,
        "crc_ok": crc_frac <= fea.MAX_CRC_BAD_FRAC,
        "offset_unc_ok": (off["uncertainty_s"] is not None
                          and off["uncertainty_s"] <= fea.MAX_OFFSET_UNC_S),
        "offset_spread_ok": (off["spread_s"] is not None
                             and off["spread_s"] <= fea.MAX_OFFSET_SPREAD_S),
        "offset_both_probes_ok": off["n"] >= 2,
        "bracket_ok": bracket_ok,
        "mark_snapshot_complete": snapshot_complete,
    }
    out = {"block": args.block, "position": args.position, "arm": args.arm,
           "start_mark": args.start_mark, "end_mark": args.end_mark,
           "window_s": T, "offset": off, "coverage": coverage,
           "crc_bad_fraction": crc_frac, "mean_power_w": mean_w,
           "energy_wh": (mean_w * T / 3600.0) if mean_w is not None else None,
           "rel_uncertainty": rel_u,
           "u_w": (mean_w * rel_u) if mean_w is not None else None,
           "v_min": integ["v_min"], "v_ge_frac": integ["v_ge_frac"],
           "samples": integ["samples"], "packets": integ["packets"],
           "crc_bad_packets": integ["crc_bad_packets"],
           "bracket_monotonic_ns": span,
           "mark_snapshot_s": [m.get("snapshot_s") if m else None
                               for m in (start, end)],
           "covariates": cov, "ddr_top_share": ddr_top,
           "thermal_mean_c": thermal, "net": net, "excursions": exc,
           "integrity": {**checks, "valid": all(checks.values())},
           "labels": {"mean_power_w": "boundary 3, whole-device at the board "
                      "DC input as wired; host-integrated from FNB58 samples",
                      "energy_wh": "mean power x window length; gaps are "
                      "budget, never filled",
                      "covariates": "associations at a stated n; nothing is "
                      "attributed to any subsystem"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"block": out["block"], "position": out["position"],
                      "arm": out["arm"], "mean_power_w": out["mean_power_w"],
                      "window_s": out["window_s"],
                      "valid": out["integrity"]["valid"]}))


# --- block statistics (pure) -----------------------------------------------

def blocks(windows):
    """Group windows into blocks and judge each block's validity.

    A block is valid when all four positions are present, every window is
    valid, and each position holds its registered arm — a re-run that
    displaced the A/B/B/A order invalidates the block rather than being
    worked around.

    The report takes ONE window per position: the final attempt. A window
    re-run under the registered policy replaces its failed attempt, which is
    disclosed in the results document rather than passed here. If two
    windows do arrive for one position, the block is invalid and the
    duplicate is recorded — keeping either one silently would let the
    analysis choose a window after seeing its value.
    """
    by_block, dupes = {}, {}
    for w in windows:
        pos = by_block.setdefault(w["block"], {})
        if w["position"] in pos:
            dupes.setdefault(w["block"], []).append(w["position"])
        pos[w["position"]] = w
    out = {}
    for b, pos in sorted(by_block.items()):
        complete = sorted(pos) == [1, 2, 3, 4]
        schedule_ok = complete and all(pos[i + 1]["arm"] == SCHEDULE[i]
                                       for i in range(4))
        valid = (complete and schedule_ok and b not in dupes
                 and all(pos[i]["integrity"]["valid"] for i in pos))
        rec = {"complete": complete, "schedule_ok": schedule_ok,
               "duplicate_positions": sorted(dupes.get(b, [])),
               "valid": valid, "positions": pos}
        if valid:
            p = {i: pos[i]["mean_power_w"] for i in pos}
            rec["d_b_w"] = (p[1] + p[4]) / 2.0 - (p[2] + p[3]) / 2.0
            # Each arm's within-block pair. A0's brackets the block (1 and 4)
            # and C1000's is adjacent (2 and 3); both enter u_block.
            rec["pair_diff_w"] = {ARM_A: abs(p[1] - p[4]),
                                  ARM_B: abs(p[2] - p[3])}
        out[b] = rec
    return out


def resolution(blk):
    """d_b statistics, u_block and the registered floor over valid blocks."""
    valid = [r for r in blk.values() if r["valid"]]
    n = len(valid)
    d = [r["d_b_w"] for r in valid]
    pair = [v for r in valid for v in r["pair_diff_w"].values()]
    u_block = max(pair) if pair else None
    sd = statistics.stdev(d) if n >= 2 else None
    scatter = (2.0 * sd / math.sqrt(n)
               if sd is not None and n >= MIN_BLOCKS else None)
    u_arm = {}
    for arm in (ARM_A, ARM_B):
        us = [w["u_w"] for r in valid for w in r["positions"].values()
              if w["arm"] == arm and w["u_w"] is not None]
        u_arm[arm] = max(us) if us else None
    budget = (u_arm[ARM_A] + u_arm[ARM_B]
              if None not in u_arm.values() else None)
    terms = [t for t in (budget, scatter, u_block) if t is not None]
    return {"n_blocks": n, "d_b_w": d,
            "mean_d_b_w": sum(d) / n if n else None,
            "sd_d_b_w": sd, "scatter_term_w": scatter,
            "scatter_term_defined": scatter is not None,
            "u_block_w": u_block, "u_arm_w": u_arm, "budget_w": budget,
            "floor_w": max(terms) if terms else None}


def pair_values(blk, key):
    """Each arm's two values of `key(window)` per valid block."""
    out = []
    for b, r in blk.items():
        if not r["valid"]:
            continue
        pos = r["positions"]
        for arm, (i, j) in ((ARM_A, (1, 4)), (ARM_B, (2, 3))):
            out.append({"block": b, "arm": arm,
                        "values": [key(pos[i]), key(pos[j])]})
    return out


def within(pairs, ok):
    """Apply `ok(v1, v2)` to every pair; missing evidence fails the pair and
    is flagged, never skipped."""
    detail, missing = [], False
    for p in pairs:
        v1, v2 = p["values"]
        if v1 is None or v2 is None:
            missing = True
            detail.append({**p, "ok": False, "evidence_missing": True})
        else:
            detail.append({**p, "ok": bool(ok(v1, v2))})
    return all(x["ok"] for x in detail) and bool(detail), detail, missing


def a72_khz(w):
    return (w.get("covariates") or {}).get("a72_mean_khz")


def correlation(windows, key):
    """Descriptive Spearman rho of power against a covariate, with n. No
    p-value is computed at any n this design reaches."""
    pts = [(w["mean_power_w"], key(w)) for w in windows
           if w["mean_power_w"] is not None and key(w) is not None]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return {"n": len(pts), "spearman": dc.spearman(xs, ys) if pts else None}


def verdict(ok):
    return "PASS" if ok else "FAIL"


def report(args):
    windows = [json.loads(Path(p).read_text()) for p in args.windows]
    blk = blocks(windows)
    res = resolution(blk)
    n = res["n_blocks"]
    valid_w = [w for r in blk.values() if r["valid"]
               for w in r["positions"].values()]

    p1 = (bool(windows) and all(w["integrity"]["valid"] for w in windows)
          and n >= MIN_BLOCKS)
    p2 = bool(windows) and all(w["v_ge_frac"] is not None
                               and w["v_ge_frac"] >= fea.RAIL_MIN_FRAC
                               for w in windows)
    snaps = [s for w in windows for s in (w.get("mark_snapshot_s") or [None])]
    p2b = bool(snaps) and all(s is not None and s <= P2B_MAX_SNAPSHOT_S
                              for s in snaps)
    p3 = res["u_block_w"] is not None and res["u_block_w"] <= P3_U_BLOCK_MAX_W
    scatter = res["scatter_term_w"]
    p4 = scatter is not None and scatter <= P4_PRECOMMITTED_W
    p4_hard = scatter is not None and scatter <= P4_HARD_W
    mean_d, floor = res["mean_d_b_w"], res["floor_w"]
    p5 = (mean_d is not None and floor is not None
          and P5_BAND_W[0] <= mean_d <= P5_BAND_W[1] and abs(mean_d) > floor)

    a72_ok, a72_detail, a72_miss = within(
        pair_values(blk, a72_khz),
        lambda a, b: abs(a - b) / ((a + b) / 2.0) <= P6_A72_REL_MAX)
    ddr = [w.get("ddr_top_share") for w in valid_w]
    ddr_miss = not ddr or any(v is None for v in ddr)
    ddr_ok = not ddr_miss and all(v >= P6_DDR_SINGLE_OP_MIN for v in ddr)
    p6 = a72_ok and ddr_ok
    p7, p7_detail, p7_miss = within(
        pair_values(blk, lambda w: w.get("thermal_mean_c")),
        lambda a, b: abs(a - b) <= P7_THERMAL_MAX_C)
    nets = [w.get("net") for w in valid_w]
    p8_miss = not nets or any(v is None for v in nets)
    p8 = not p8_miss and all(v["rx_bytes"] <= P8_NET_MAX_BYTES
                             and v["tx_bytes"] <= P8_NET_MAX_BYTES
                             for v in nets)
    p9, p9_detail, p9_miss = within(
        pair_values(blk, lambda w: (w.get("excursions") or {}).get("duty")),
        lambda a, b: abs(a - b) <= P9_DUTY_MAX)

    if n < MIN_BLOCKS:
        floor_lowered = "not_resolved"
    elif floor is None or floor >= P4_HARD_W:
        floor_lowered = "no"            # interpretation 1, before P4's verdict
    elif p4:
        floor_lowered = "yes"
    else:
        floor_lowered = "partial"
    lowered = floor_lowered in ("yes", "partial")

    evidence_ok = not (a72_miss or ddr_miss or p7_miss or p8_miss or p9_miss)
    preds = {"P1_windows_valid": verdict(p1), "P2_rail_held": verdict(p2),
             "P2b_mark_cheap": verdict(p2b),
             "P3_drift_slow_vs_block": verdict(p3),
             "P4_beats_60_floor": verdict(p4),
             "P4_hard_beats_27_3_mW": verdict(p4_hard),
             "P5_60_saving_reproduces": verdict(p5),
             "P6_governors_stable": verdict(p6),
             "P7_thermal_stable": verdict(p7), "P8_wifi_quiet": verdict(p8),
             "P9_excursions_stable": verdict(p9)}
    correlations = {
        "thermal_mean_c": correlation(valid_w, lambda w: w.get("thermal_mean_c")),
        "net_bytes": correlation(valid_w, lambda w: (
            None if w.get("net") is None
            else w["net"]["rx_bytes"] + w["net"]["tx_bytes"])),
        "excursion_duty": correlation(valid_w, lambda w: (
            w.get("excursions") or {}).get("duty")),
    }
    out = {"windows": windows,
           "blocks": {str(b): {k: v for k, v in r.items() if k != "positions"}
                      for b, r in blk.items()},
           "resolution": res, "predictions": preds,
           "prediction_detail": {"P6_a72_pairs": a72_detail,
                                 "P6_ddr_top_shares": ddr,
                                 "P7_pairs": p7_detail, "P9_pairs": p9_detail},
           "correlations": correlations,
           "comparisons_made": len(correlations),
           "floor_lowered": floor_lowered,
           "standing_floor_w": floor if lowered else P4_HARD_W,
           "standing_floor_design": (
               "this blocked A/B/B/A design, 240 s windows" if lowered
               else "#60's two-pass design (u_repeat); not lowered here"),
           "question_answered": p1 and p2 and n >= MIN_BLOCKS and evidence_ok,
           "labels": {
               "floor_w": "max(u_a + u_b, 2*SD(d_b)/sqrt(n_blocks), u_block)"
                          "; scatter term dropped below three valid blocks",
               "correlations": "descriptive Spearman with n; no p-value",
               "causation": "NOT established: no candidate is manipulated"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({**preds, "n_blocks": n, "floor_w": floor,
                      "u_block_w": res["u_block_w"],
                      "scatter_term_w": scatter,
                      "floor_lowered": floor_lowered,
                      "question_answered": out["question_answered"]}))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    wp = sub.add_parser("window")
    for flag in ("--log", "--marks", "--offsets", "--start-mark",
                 "--end-mark", "--arm", "--out"):
        wp.add_argument(flag, required=True)
    wp.add_argument("--block", type=int, required=True)
    wp.add_argument("--position", type=int, required=True,
                    choices=(1, 2, 3, 4))
    wp.add_argument("--bracket", nargs="+", required=True,
                    help="the arm's live_run.json")
    wp.set_defaults(func=window)
    rp = sub.add_parser("report")
    rp.add_argument("--windows", nargs="+", required=True)
    rp.add_argument("--out", required=True)
    rp.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
