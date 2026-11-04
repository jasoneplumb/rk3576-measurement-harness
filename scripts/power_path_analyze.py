#!/usr/bin/env python3
"""Power-path session analysis (issue #67): registered rules for the
fixed-CPU-clock power-path session (docs/preregistration-power-path.md, #82).

Per-window power, the per-window budget, the [230, 270] s bound and #67's ten
validity checks are reused **by import**: `window()` calls
`drift_session_analyze.window()` unchanged (frozen by #67's registration) and
adds only what this registration adds.

New here, and part of this registration (constants below):
- arms A0 and C1000, both CPU policies pinned at `performance` for the whole
  session; the alternating schedule (odd blocks A0 C1000 C1000 A0, even blocks
  C1000 A0 A0 C1000);
- the eleventh check (both policies read `performance` at both marks) and the
  twelfth (both marks carry non-empty regulator and USB tables naming the same
  regulators and devices);
- the pin share per policy (time-in-state at its maximum over the window);
- the power-path covariates: regulator events, per-regulator set point at the
  start mark, per-USB-device in-window active share;
- block statistics as #78's, with arms in place of conditions, d_b =
  mean(A0) - mean(C1000), #67's resolution rule;
- P1-P7, the nomination rule and the five-valued path_verdict.

Interpretations the registered text leaves open, fixed here before any window
and each named so a reader can see it:
1. P3, P7 and the nomination rule use every valid window ("every valid
   window", "A0's valid windows"), whether or not its block is valid. P4, P5
   and the separation breakdown use valid blocks only, as block statistics.
2. A covariate is eligible for nomination only when it is present in every
   valid A0 window. One missing in any of them is reported `incomplete` and
   cannot be nominated, so a covariate is never silently judged on a subset.
3. "Not constant" means at least two distinct values across the valid A0
   windows (exact comparison; set points are integers in uV, active shares
   are ratios of integer ms counters).
4. |rho| >= 0.80 is inclusive. The comparison count is the number of eligible,
   non-constant covariates over A0.
5. A USB device's active share is undefined, and the covariate absent for that
   window, when its active + suspended delta is zero.
6. u_a + u_b is the worst per-window budget of each arm over valid blocks; SD
   is the sample SD; P4 is strict (>), P5's clauses inclusive (<=).
7. Regulator events count a regulator once if any of state, microvolts or
   opmode differs between the window's two marks, over regulators present at
   both marks.

Nothing in this file may change after the first measured window.

The extended mark record adds to #67's (scripts/drift_mark.py):
  "regulators": {name: {"state", "microvolts", "opmode", "num_users"}},
  "usb": {device: {"control", "runtime_status", "active_ms", "suspended_ms"}},
  "wifi_pm": {"control", "runtime_status"} or null

  window --log L --marks M --offsets O --start-mark A --end-mark B
         --block N --position P --arm A0|C1000 --bracket F [F] --out W.json
  report --windows W.json [W.json ...] --out REPORT.json
"""
import argparse
import contextlib
import io
import json
import math
import statistics
from pathlib import Path

import drift_correlate as dc
import drift_session_analyze as dsa
import fnb58_energy_analyze as fea
import residency

# --- registered constants (docs/preregistration-power-path.md) -------------
ARMS = ("A0", "C1000")
SCHEDULE_ODD = ("A0", "C1000", "C1000", "A0")      # blocks 1, 3, 5
SCHEDULE_EVEN = ("C1000", "A0", "A0", "C1000")     # blocks 2, 4, 6
BRACKETING, ADJACENT = (1, 4), (2, 3)
PIN_GOVERNOR = "performance"
PIN_MAX_KHZ = {"policy4": "2208000", "policy0": "2016000"}   # A72, A53
MIN_BLOCKS = 3
P2B_MAX_SNAPSHOT_S = dsa.P2B_MAX_SNAPSHOT_S      # 1.0 s
P3_PIN_SHARE_MIN = 0.999
P4_U_A0_MIN_W = 0.0273           # the standing floor, strictly above
P5_U_C1000_MAX_W = 0.0148        # #67's worst C1000 within-block pair
P5_R_C1000_MAX_W = 0.0409        # #67's C1000 12-window range
P6_RHO_MIN = 0.80                # nomination: |rho| over A0's valid windows
P7_DDR_SINGLE_OP_MIN = dsa.P6_DDR_SINGLE_OP_MIN  # 0.999
P7_NET_MAX_BYTES = dsa.P8_NET_MAX_BYTES          # 1,000,000 B
STANDING_FLOOR_W = 0.0273
verdict = dsa.verdict


def schedule(block):
    return SCHEDULE_ODD if block % 2 else SCHEDULE_EVEN


def pair_positions(block, arm):
    return ((BRACKETING, "bracketing") if schedule(block)[0] == arm
            else (ADJACENT, "adjacent"))


# --- per-window pieces (pure) ----------------------------------------------

def pin_held(start, end):
    def govs(m):
        return {p: ((m or {}).get("cpufreq") or {}).get(p, {}).get("governor")
                for p in PIN_MAX_KHZ}
    at = [govs(start), govs(end)]
    return all(g == PIN_GOVERNOR for m in at for g in m.values()), at


def path_complete(start, end):
    """The twelfth check."""
    if start is None or end is None:
        return False
    for key in ("regulators", "usb"):
        a, b = start.get(key), end.get(key)
        if not a or not b or set(a) != set(b):
            return False
    return True


def pin_shares(delta):
    out = {}
    for pol, khz in PIN_MAX_KHZ.items():
        tab = (delta["cpufreq"].get(pol) or {}).get("khz") or {}
        out[pol] = (tab.get(khz) or {}).get("share")
    return out


def path_covariates(start, end):
    """Interpretations 5 and 7. Keys are stable names for the report."""
    cov = {}
    ra, rb = start.get("regulators") or {}, end.get("regulators") or {}
    both = sorted(set(ra) & set(rb))
    cov["regulator_events"] = sum(
        1 for r in both
        if any(ra[r].get(k) != rb[r].get(k)
               for k in ("state", "microvolts", "opmode")))
    for r in both:
        uv = ra[r].get("microvolts")
        if isinstance(uv, int):
            cov[f"reg:{r}:uV"] = uv
    ua, ub = start.get("usb") or {}, end.get("usb") or {}
    for d in sorted(set(ua) & set(ub)):
        try:
            act = ub[d]["active_ms"] - ua[d]["active_ms"]
            sus = ub[d]["suspended_ms"] - ua[d]["suspended_ms"]
        except (KeyError, TypeError):
            continue
        if act + sus > 0:
            cov[f"usb:{d}:active_share"] = act / (act + sus)
    return cov


def window(args):
    if args.arm not in ARMS:
        raise SystemExit(f"arm must be one of {ARMS}")
    with contextlib.redirect_stdout(io.StringIO()):   # its summary line
        dsa.window(args)
    out = json.loads(Path(args.out).read_text())
    marks = dsa.load_marks(args.marks)
    start, end = marks.get(args.start_mark), marks.get(args.end_mark)
    held, at = pin_held(start, end)
    complete = path_complete(start, end)
    shares, cov = {p: None for p in PIN_MAX_KHZ}, None
    if start is not None and end is not None:
        try:
            shares = pin_shares(residency.delta(start["residency"],
                                                end["residency"]))
        except (ValueError, KeyError, TypeError):
            pass
        if complete:
            cov = path_covariates(start, end)
    integ = {k: v for k, v in out["integrity"].items() if k != "valid"}
    integ["pin_held"] = held
    integ["power_path_complete"] = complete
    out["integrity"] = {**integ, "valid": all(integ.values())}
    out.update({"pin_governors_at_marks": at, "pin_shares": shares,
                "path_covariates": cov})
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"block": out["block"], "position": out["position"],
                      "arm": out["arm"], "mean_power_w": out["mean_power_w"],
                      "pin_shares": shares, "valid": out["integrity"]["valid"]}))


# --- block statistics (pure) -----------------------------------------------

def blocks(windows):
    by_block, dupes = {}, {}
    for w in windows:
        pos = by_block.setdefault(w["block"], {})
        if w["position"] in pos:
            dupes.setdefault(w["block"], []).append(w["position"])
        pos[w["position"]] = w
    out = {}
    for b, pos in sorted(by_block.items()):
        complete = sorted(pos) == [1, 2, 3, 4]
        schedule_ok = complete and all(pos[i + 1]["arm"] == schedule(b)[i]
                                       for i in range(4))
        valid = (complete and schedule_ok and b not in dupes
                 and all(pos[i]["integrity"]["valid"] for i in pos))
        rec = {"orientation": "-".join(schedule(b)), "complete": complete,
               "schedule_ok": schedule_ok,
               "duplicate_positions": sorted(dupes.get(b, [])),
               "valid": valid, "positions": pos}
        if valid:
            p = {i: pos[i]["mean_power_w"] for i in pos}
            mean = {a: statistics.fmean(p[i] for i in pair_positions(b, a)[0])
                    for a in ARMS}
            rec["d_b_w"] = mean["A0"] - mean["C1000"]
            rec["pairs"] = {}
            for a in ARMS:
                (i, j), kind = pair_positions(b, a)
                rec["pairs"][a] = {"kind": kind, "positions": [i, j],
                                   "diff_w": abs(p[i] - p[j])}
        out[b] = rec
    return out


def _max(xs):
    return max(xs) if xs else None


def per_arm(blk):
    valid = [r for r in blk.values() if r["valid"]]
    out = {}
    for a in ARMS:
        pairs = [r["pairs"][a] for r in valid]
        br = [x["diff_w"] for x in pairs if x["kind"] == "bracketing"]
        adj = [x["diff_w"] for x in pairs if x["kind"] == "adjacent"]
        powers = [w["mean_power_w"] for r in valid
                  for w in r["positions"].values() if w["arm"] == a]
        out[a] = {"u_w": _max(br + adj), "u_br_w": _max(br), "n_br": len(br),
                  "u_adj_w": _max(adj), "n_adj": len(adj),
                  "range_w": (max(powers) - min(powers)) if powers else None,
                  "n_windows": len(powers)}
    return out


def resolution(blk, arm):
    valid = [r for r in blk.values() if r["valid"]]
    n = len(valid)
    d = [r["d_b_w"] for r in valid]
    sd = statistics.stdev(d) if n >= 2 else None
    scatter = (2.0 * sd / math.sqrt(n)
               if sd is not None and n >= MIN_BLOCKS else None)
    us = [arm[a]["u_w"] for a in ARMS]
    u_block = max(us) if None not in us else None
    u_arm = {}
    for a in ARMS:
        vals = [w["u_w"] for r in valid for w in r["positions"].values()
                if w["arm"] == a and w["u_w"] is not None]
        u_arm[a] = max(vals) if vals else None
    budget = sum(u_arm.values()) if None not in u_arm.values() else None
    terms = [t for t in (budget, scatter, u_block) if t is not None]
    floor = max(terms) if terms else None
    mean_d = sum(d) / n if n else None
    return {"n_blocks": n, "d_b_w": d, "mean_d_b_w": mean_d, "sd_d_b_w": sd,
            "scatter_term_w": scatter, "u_block_w": u_block,
            "u_arm_budget_w": u_arm, "budget_w": budget, "floor_w": floor,
            "mean_d_b_resolved": (mean_d is not None and floor is not None
                                  and abs(mean_d) > floor)}


def nominations(valid_windows):
    """P6 over A0's valid windows; every covariate's rho reported for both
    arms. Interpretations 2-4."""
    a0 = [w for w in valid_windows if w["arm"] == "A0"]
    keys = sorted({k for w in valid_windows
                   for k in (w.get("path_covariates") or {})})
    table, nominated, compared = {}, [], 0
    for k in keys:
        row = {}
        for a in ARMS:
            ws = [w for w in valid_windows if w["arm"] == a]
            pts = [(w["mean_power_w"], (w.get("path_covariates") or {}).get(k))
                   for w in ws]
            present = [(p, v) for p, v in pts if v is not None]
            vals = {v for _, v in present}
            rho = (dc.spearman([p for p, _ in present], [v for _, v in present])
                   if len(present) >= 3 and len(vals) >= 2 else None)
            row[a] = {"n": len(present), "of": len(ws),
                      "distinct": len(vals), "spearman": rho}
        a0row = row["A0"]
        if a0row["n"] < len(a0) or not a0:
            status = "incomplete"
        elif a0row["distinct"] < 2:
            status = "constant"
        else:
            compared += 1
            rho = a0row["spearman"]
            status = ("nominated" if rho is not None
                      and abs(rho) >= P6_RHO_MIN else "not_nominated")
            if status == "nominated":
                nominated.append(k)
        table[k] = {**row, "status": status}
    return {"table": table, "nominated": nominated,
            "comparisons_made": compared}


def path_verdict(n_blocks, p3, p4, p6):
    if n_blocks < MIN_BLOCKS:
        return "not_resolved"
    if not p3:
        return "inconclusive_pin_failed"
    if not p4:
        return "inconclusive_no_wander"
    return "nominated" if p6 else "none_nominated"


def report(args):
    windows = [json.loads(Path(p).read_text()) for p in args.windows]
    blk = blocks(windows)
    arm = per_arm(blk)
    res = resolution(blk, arm)
    n = res["n_blocks"]
    valid_w = [w for w in windows if w["integrity"]["valid"]]

    p1 = (bool(windows) and all(w["integrity"]["valid"] for w in windows)
          and n >= MIN_BLOCKS)
    p2 = bool(windows) and all(w["v_ge_frac"] is not None
                               and w["v_ge_frac"] >= fea.RAIL_MIN_FRAC
                               for w in windows)
    snaps = [s for w in windows for s in (w.get("mark_snapshot_s") or [None])]
    p2b = bool(snaps) and all(s is not None and s <= P2B_MAX_SNAPSHOT_S
                              for s in snaps)
    shares = [s for w in valid_w for s in (w.get("pin_shares") or {}).values()]
    p3_miss = (not valid_w or any(s is None for s in shares)
               or len(shares) != len(valid_w) * len(PIN_MAX_KHZ))
    p3 = not p3_miss and all(s >= P3_PIN_SHARE_MIN for s in shares)
    u_a0 = arm["A0"]["u_w"]
    p4 = u_a0 is not None and u_a0 > P4_U_A0_MIN_W
    u_c, r_c = arm["C1000"]["u_w"], arm["C1000"]["range_w"]
    p5_u = u_c is not None and u_c <= P5_U_C1000_MAX_W
    p5_r = r_c is not None and r_c <= P5_R_C1000_MAX_W
    nom = nominations(valid_w)
    p6 = bool(nom["nominated"])
    ddr = [w.get("ddr_top_share") for w in valid_w]
    nets = [w.get("net") for w in valid_w]
    p7_miss = (not valid_w or any(v is None for v in ddr)
               or any(v is None for v in nets))
    p7 = (not p7_miss and all(v >= P7_DDR_SINGLE_OP_MIN for v in ddr)
          and all(v["rx_bytes"] <= P7_NET_MAX_BYTES
                  and v["tx_bytes"] <= P7_NET_MAX_BYTES for v in nets))

    preds = {"P1_windows_valid": verdict(p1), "P2_rail_held": verdict(p2),
             "P2b_mark_cheap": verdict(p2b), "P3_pin_holds": verdict(p3),
             "P4_a0_wanders_pinned": verdict(p4),
             "P5_c1000_repeats_pinned": verdict(p5_u and p5_r),
             "P5_u_clause": verdict(p5_u), "P5_range_clause": verdict(p5_r),
             "P6_path_covariate_nominated": verdict(p6),
             "P7_ddr_wifi_quiet": verdict(p7)}
    pv = path_verdict(n, p3, p4, p6)
    thermal = {}
    for a in ARMS:
        ts = [w["thermal_mean_c"] for w in valid_w
              if w["arm"] == a and w.get("thermal_mean_c") is not None]
        thermal[a] = {"mean_c": statistics.fmean(ts) if ts else None,
                      "n": len(ts)}
    out = {"windows": windows,
           "blocks": {str(b): {k: v for k, v in r.items() if k != "positions"}
                      for b, r in blk.items()},
           "per_arm": arm, "resolution": res, "predictions": preds,
           "nominations": nom, "path_verdict": pv,
           "prediction_detail": {"P3_evidence_missing": p3_miss,
                                 "P7_evidence_missing": p7_miss},
           "thermal_by_arm": thermal,
           "standing_floor_w": STANDING_FLOOR_W,
           "labels": {
               "mean_power_w": "boundary 3, whole-device at the board DC "
                               "input as wired; host-integrated from FNB58 "
                               "samples",
               "nominations": "descriptive Spearman with n and the "
                              "comparison count; no p-value; a nominated "
                              "covariate is a candidate, not a cause",
               "regulators": "voltages, states and modes, not currents; "
                             "nothing here is per-rail energy"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({**preds, "n_blocks": n, "u_a0_w": u_a0,
                      "u_c1000_w": u_c, "range_c1000_w": r_c,
                      "nominated": nom["nominated"],
                      "comparisons_made": nom["comparisons_made"],
                      "path_verdict": pv}))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    wp = sub.add_parser("window")
    for flag in ("--log", "--marks", "--offsets", "--start-mark",
                 "--end-mark", "--out"):
        wp.add_argument(flag, required=True)
    wp.add_argument("--block", type=int, required=True)
    wp.add_argument("--position", type=int, required=True,
                    choices=(1, 2, 3, 4))
    wp.add_argument("--arm", required=True, choices=ARMS)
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
