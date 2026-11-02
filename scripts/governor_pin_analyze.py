#!/usr/bin/env python3
"""Governor-pin session analysis (issue #67): registered rules for the
A72-governor control session (docs/preregistration-governor-pin.md, #75).

Per-window power, the per-window budget 2*u_offset/T + gap fraction +
CRC-bad fraction, the [230, 270] s window bound, the instrumented mark and
#67's ten validity checks are reused **by import**: `window()` below calls
`drift_session_analyze.window()` unchanged (that file is frozen by #67's
registration) and adds only what this registration adds. The covariates,
including the P3 manipulation share `a72_max_khz_share`, come from
`drift_correlate.covariates()` through it, unchanged.

New here, and part of this registration (constants below):
- one arm, A0, under two conditions of the policy4 (A72) cpufreq governor:
  OD = ondemand, PF = performance;
- the eleventh validity check: at both instrumented marks policy4's governor
  reads the window's condition, and the governor log holds that window's
  step-0 write with requested == read_back == the condition's governor;
- the alternating schedule (odd blocks OD, PF, PF, OD; even blocks PF, OD,
  OD, PF), block validity, per-condition pair differences labeled bracketing
  (positions 1 and 4) or adjacent (positions 2 and 3), u_c, u_c^br, u_c^adj,
  the session range R_c, and d_b = mean(PF) - mean(OD);
- #67's resolution rule max(u_a + u_b, 2*SD(d_b)/sqrt(n_blocks), u_block)
  with u_block = max(u_OD, u_PF), falling back below three valid blocks;
- the predictions P1-P9 and the five-valued governor_verdict.

Interpretations the registered text leaves open, fixed here before any window
and each named so a reader can see it:
1. "That window's step-0 write" is the latest governor-log record whose
   monotonic_s precedes the arm's bracket start (live_run.json) by at most
   GOV_WRITE_MAX_LEAD_S. Step 0 runs just before the offset probe and the
   arm launch; the previous window's write is >= ~400 s earlier, so a
   missing write can never be satisfied by a predecessor's.
2. P3, P8 and P9 are judged over every valid window ("every valid PF
   window", "every valid window"), whether or not its block is valid. P4-P7
   and the separation breakdown use valid blocks only, as block statistics.
3. P4 is strict: u_OD must exceed 27.3 mW. P5's two clauses are inclusive.
4. R_c is max - min window power over condition c's windows in valid blocks.
5. u_a + u_b is the worst per-window budget of each condition over the valid
   blocks, as #67's interpretation 6.
6. SD(d_b) is the sample SD (n - 1), as #67's interpretation 7.
7. A window "follows a switch" when the window before it in (block,
   position) order ran the other condition. The session's first window
   follows no window and is reported as None.
8. A PF window with no a72_max_khz_share fails P3 and is flagged as missing
   evidence, never skipped. P6's reading is `no_reading` when either of the
   OD separation maxima is undefined.
9. P7 is strict: mean d_b < 0. With no valid block it is FAIL (and the
   verdict is already `not_resolved`).

Nothing in this file may change after the first measured window.

The governor log, one JSON line per `governor_pin_board.sh set` call:
  {"utc", "monotonic_s", "requested", "read_back"}

  window --log L --marks M --offsets O --govlog G --start-mark A --end-mark B
         --block N --position P --condition OD|PF --bracket F [F] --out W.json
  report --windows W.json [W.json ...] --out REPORT.json
"""
import argparse
import contextlib
import io
import json
import math
import statistics
from pathlib import Path

import drift_session_analyze as dsa
import fnb58_energy_analyze as fea
import fnb58_stage6_energy_analyze as s6e

# --- registered constants (docs/preregistration-governor-pin.md) ------------
ARM = "A0"
CONDITIONS = {"OD": "ondemand", "PF": "performance"}
SCHEDULE_ODD = ("OD", "PF", "PF", "OD")     # blocks 1, 3, 5
SCHEDULE_EVEN = ("PF", "OD", "OD", "PF")    # blocks 2, 4, 6
BRACKETING, ADJACENT = (1, 4), (2, 3)
A72_POLICY = "policy4"
MIN_BLOCKS = 3                      # below this the scatter term is undefined
GOV_WRITE_MAX_LEAD_S = 120.0        # interpretation 1
P2B_MAX_SNAPSHOT_S = dsa.P2B_MAX_SNAPSHOT_S     # 1.0 s, as #67
P3_MAX_SHARE_MIN = 0.999            # P3: PF time at 2208 MHz
P4_U_OD_MIN_W = 0.0273              # P4: the standing floor, strictly above
P5_U_PF_MAX_W = 0.0148              # P5: #67's worst C1000 within-block pair
P5_R_PF_MAX_W = 0.0409              # P5: #67's C1000 12-window range
P6_WANDER_W = 0.0273                # P6 reading rule: "wanders"
P6_STABLE_W = 0.0148                # P6 reading rule: "repeats"
P8_DDR_SINGLE_OP_MIN = dsa.P6_DDR_SINGLE_OP_MIN  # 0.999, #67's P6 DDR clause
P9_NET_MAX_BYTES = dsa.P8_NET_MAX_BYTES          # 1,000,000 B, #67's P8
STANDING_FLOOR_W = 0.0273           # #60's u_repeat, confirmed by #67


def schedule(block):
    return SCHEDULE_ODD if block % 2 else SCHEDULE_EVEN


def pair_positions(block, cond):
    """(positions, kind) of condition `cond`'s pair in `block`."""
    sched = schedule(block)
    if sched[0] == cond:
        return BRACKETING, "bracketing"
    return ADJACENT, "adjacent"


# --- per-window pieces (pure) ----------------------------------------------

def load_govlog(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


def step0_write(govlog, bracket_start_ns):
    """Interpretation 1: the latest record within GOV_WRITE_MAX_LEAD_S before
    the arm's bracket start; None when there is none."""
    if bracket_start_ns is None:
        return None
    t = bracket_start_ns / 1e9
    cands = [r for r in govlog
             if isinstance(r.get("monotonic_s"), (int, float))
             and t - GOV_WRITE_MAX_LEAD_S <= r["monotonic_s"] < t]
    return max(cands, key=lambda r: r["monotonic_s"]) if cands else None


def mark_governor(rec):
    if rec is None:
        return None
    return ((rec.get("cpufreq") or {}).get(A72_POLICY) or {}).get("governor")


def governor_check(cond, start, end, write):
    want = CONDITIONS[cond]
    at_marks = [mark_governor(start), mark_governor(end)]
    write_ok = (write is not None and write.get("requested") == want
                and write.get("read_back") == want)
    return {"expected": want, "at_marks": at_marks,
            "marks_ok": at_marks == [want, want], "step0_write": write,
            "write_ok": write_ok}


def window(args):
    if args.condition not in CONDITIONS:
        raise SystemExit(f"condition must be one of {sorted(CONDITIONS)}")
    base = argparse.Namespace(
        log=args.log, marks=args.marks, offsets=args.offsets,
        start_mark=args.start_mark, end_mark=args.end_mark,
        block=args.block, position=args.position, arm=ARM,
        bracket=args.bracket, out=args.out)
    with contextlib.redirect_stdout(io.StringIO()):   # its summary line
        dsa.window(base)
    out = json.loads(Path(args.out).read_text())

    marks = dsa.load_marks(args.marks)
    span = s6e.bracket_span(args.bracket)
    gov = governor_check(args.condition, marks.get(args.start_mark),
                         marks.get(args.end_mark),
                         step0_write(load_govlog(args.govlog),
                                     span[0] if span else None))
    integ = {k: v for k, v in out["integrity"].items() if k != "valid"}
    integ["governor_held"] = gov["marks_ok"] and gov["write_ok"]
    out["integrity"] = {**integ, "valid": all(integ.values())}
    out["condition"] = args.condition
    out["governor"] = gov
    out["a72_max_khz_share"] = (out.get("covariates") or {}).get(
        "a72_max_khz_share")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"block": out["block"], "position": out["position"],
                      "condition": args.condition,
                      "mean_power_w": out["mean_power_w"],
                      "a72_max_khz_share": out["a72_max_khz_share"],
                      "valid": out["integrity"]["valid"]}))


# --- block statistics (pure) -----------------------------------------------

def blocks(windows):
    """Group windows into blocks and judge each block's validity.

    A block is valid when all four positions are present, every window is
    valid, every window is arm A0, and each position holds the condition the
    block's orientation registers. As in #67, one window per position is
    passed (the final attempt); a duplicate invalidates the block and is
    recorded rather than resolved by choosing one.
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
        schedule_ok = complete and all(
            pos[i + 1].get("condition") == schedule(b)[i]
            and pos[i + 1].get("arm") == ARM for i in range(4))
        valid = (complete and schedule_ok and b not in dupes
                 and all(pos[i]["integrity"]["valid"] for i in pos))
        rec = {"orientation": "-".join(schedule(b)), "complete": complete,
               "schedule_ok": schedule_ok,
               "duplicate_positions": sorted(dupes.get(b, [])),
               "valid": valid, "positions": pos}
        if valid:
            p = {i: pos[i]["mean_power_w"] for i in pos}
            mean = {c: statistics.fmean(p[i] for i in pair_positions(b, c)[0])
                    for c in CONDITIONS}
            rec["d_b_w"] = mean["PF"] - mean["OD"]
            rec["pairs"] = {}
            for c in CONDITIONS:
                (i, j), kind = pair_positions(b, c)
                rec["pairs"][c] = {"kind": kind, "positions": [i, j],
                                   "diff_w": abs(p[i] - p[j])}
        out[b] = rec
    return out


def _max_or_none(xs):
    return max(xs) if xs else None


def per_condition(blk):
    """u_c, u_c^br, u_c^adj with pair counts, and R_c, over valid blocks."""
    valid = [r for r in blk.values() if r["valid"]]
    out = {}
    for c in CONDITIONS:
        pairs = [r["pairs"][c] for r in valid]
        br = [x["diff_w"] for x in pairs if x["kind"] == "bracketing"]
        adj = [x["diff_w"] for x in pairs if x["kind"] == "adjacent"]
        powers = [w["mean_power_w"] for r in valid
                  for w in r["positions"].values() if w["condition"] == c]
        out[c] = {"u_w": _max_or_none(br + adj),
                  "u_br_w": _max_or_none(br), "n_br": len(br),
                  "u_adj_w": _max_or_none(adj), "n_adj": len(adj),
                  "range_w": (max(powers) - min(powers)) if powers else None,
                  "n_windows": len(powers)}
    return out


def resolution(blk, cond):
    """d_b statistics and #67's floor rule over valid blocks."""
    valid = [r for r in blk.values() if r["valid"]]
    n = len(valid)
    d = [r["d_b_w"] for r in valid]
    sd = statistics.stdev(d) if n >= 2 else None
    scatter = (2.0 * sd / math.sqrt(n)
               if sd is not None and n >= MIN_BLOCKS else None)
    us = [cond[c]["u_w"] for c in CONDITIONS]
    u_block = max(us) if None not in us else None
    u_cond = {}
    for c in CONDITIONS:
        vals = [w["u_w"] for r in valid for w in r["positions"].values()
                if w["condition"] == c and w["u_w"] is not None]
        u_cond[c] = max(vals) if vals else None
    budget = (sum(u_cond.values()) if None not in u_cond.values() else None)
    terms = [t for t in (budget, scatter, u_block) if t is not None]
    floor = max(terms) if terms else None
    mean_d = sum(d) / n if n else None
    return {"n_blocks": n, "d_b_w": d, "mean_d_b_w": mean_d, "sd_d_b_w": sd,
            "scatter_term_w": scatter, "scatter_term_defined": scatter is not None,
            "u_block_w": u_block, "u_cond_budget_w": u_cond,
            "budget_w": budget, "floor_w": floor,
            "mean_d_b_resolved": (mean_d is not None and floor is not None
                                  and abs(mean_d) > floor)}


def separation_reading(od):
    """P6's registered reading rule over the OD separation maxima."""
    br, adj = od["u_br_w"], od["u_adj_w"]
    if br is None or adj is None:
        return "no_reading"
    if adj > P6_WANDER_W:
        return "not_separation"          # wanders even between adjacent windows
    if adj <= P6_STABLE_W and br > P6_WANDER_W:
        return "needs_wider_separation"  # consistent with #67 finding 5
    return "no_reading"


def follows_switch(windows):
    """Interpretation 7, keyed by (block, position)."""
    order = sorted(windows, key=lambda w: (w["block"], w["position"]))
    out, prev = {}, None
    for w in order:
        out[(w["block"], w["position"])] = (
            None if prev is None else prev["condition"] != w["condition"])
        prev = w
    return out


verdict = dsa.verdict


def governor_verdict(n_blocks, p3, p4, p5):
    """The five registered values, checked in the registered order."""
    if n_blocks < MIN_BLOCKS:
        return "not_resolved"
    if not p3:
        return "inconclusive_pin_failed"
    if not p4:
        return "inconclusive_no_wander"
    return "supported" if p5 else "not_supported"


def report(args):
    windows = [json.loads(Path(p).read_text()) for p in args.windows]
    blk = blocks(windows)
    cond = per_condition(blk)
    res = resolution(blk, cond)
    n = res["n_blocks"]
    valid_w = [w for w in windows if w["integrity"]["valid"]]
    block_w = [w for r in blk.values() if r["valid"]
               for w in r["positions"].values()]

    p1 = (bool(windows) and all(w["integrity"]["valid"] for w in windows)
          and n >= MIN_BLOCKS)
    p2 = bool(windows) and all(w["v_ge_frac"] is not None
                               and w["v_ge_frac"] >= fea.RAIL_MIN_FRAC
                               for w in windows)
    snaps = [s for w in windows for s in (w.get("mark_snapshot_s") or [None])]
    p2b = bool(snaps) and all(s is not None and s <= P2B_MAX_SNAPSHOT_S
                              for s in snaps)

    pf_shares = [w.get("a72_max_khz_share") for w in valid_w
                 if w["condition"] == "PF"]
    p3_miss = any(s is None for s in pf_shares)
    p3 = (bool(pf_shares) and not p3_miss
          and all(s >= P3_MAX_SHARE_MIN for s in pf_shares))
    od_shares = [w.get("a72_max_khz_share") for w in valid_w
                 if w["condition"] == "OD"]

    u_od = cond["OD"]["u_w"]
    p4 = u_od is not None and u_od > P4_U_OD_MIN_W
    u_pf, r_pf = cond["PF"]["u_w"], cond["PF"]["range_w"]
    p5_u = u_pf is not None and u_pf <= P5_U_PF_MAX_W
    p5_r = r_pf is not None and r_pf <= P5_R_PF_MAX_W
    p5 = p5_u and p5_r
    mean_d = res["mean_d_b_w"]
    p7 = mean_d is not None and mean_d < 0

    ddr = [w.get("ddr_top_share") for w in valid_w]
    p8_miss = not ddr or any(v is None for v in ddr)
    p8 = not p8_miss and all(v >= P8_DDR_SINGLE_OP_MIN for v in ddr)
    nets = [w.get("net") for w in valid_w]
    p9_miss = not nets or any(v is None for v in nets)
    p9 = not p9_miss and all(v["rx_bytes"] <= P9_NET_MAX_BYTES
                             and v["tx_bytes"] <= P9_NET_MAX_BYTES
                             for v in nets)

    sw = follows_switch(windows)
    per_window = [{"block": w["block"], "position": w["position"],
                   "condition": w["condition"],
                   "mean_power_w": w["mean_power_w"],
                   "valid": w["integrity"]["valid"],
                   "follows_switch": sw[(w["block"], w["position"])],
                   "a72_max_khz_share": w.get("a72_max_khz_share"),
                   "a72_mean_khz": (w.get("covariates") or {}).get(
                       "a72_mean_khz"),
                   "thermal_mean_c": w.get("thermal_mean_c"),
                   "excursion_duty": (w.get("excursions") or {}).get("duty")}
                  for w in sorted(windows,
                                  key=lambda w: (w["block"], w["position"]))]
    thermal = {}
    correlations = {}
    for c in CONDITIONS:
        ws = [w for w in block_w if w["condition"] == c]
        ts = [w["thermal_mean_c"] for w in ws
              if w.get("thermal_mean_c") is not None]
        thermal[c] = {"mean_c": statistics.fmean(ts) if ts else None,
                      "n": len(ts)}
        correlations[f"{c}_power_vs_thermal"] = dsa.correlation(
            ws, lambda w: w.get("thermal_mean_c"))

    preds = {"P1_windows_valid": verdict(p1), "P2_rail_held": verdict(p2),
             "P2b_mark_cheap": verdict(p2b),
             "P3_pin_holds": verdict(p3),
             "P4_wander_reproduces_unpinned": verdict(p4),
             "P5_pinned_repeats": verdict(p5),
             "P5_u_pf_clause": verdict(p5_u),
             "P5_range_pf_clause": verdict(p5_r),
             "P7_pinned_draws_less": verdict(p7),
             "P8_ddr_held": verdict(p8), "P9_wifi_quiet": verdict(p9)}
    gv = governor_verdict(n, p3, p4, p5)
    out = {"windows": windows,
           "blocks": {str(b): {k: v for k, v in r.items() if k != "positions"}
                      for b, r in blk.items()},
           "per_condition": cond, "resolution": res, "predictions": preds,
           "P6_separation": {"OD": {k: cond["OD"][k] for k in
                                    ("u_br_w", "n_br", "u_adj_w", "n_adj")},
                             "PF": {k: cond["PF"][k] for k in
                                    ("u_br_w", "n_br", "u_adj_w", "n_adj")},
                             "reading": separation_reading(cond["OD"])},
           "prediction_detail": {"P3_pf_shares": pf_shares,
                                 "P3_evidence_missing": p3_miss,
                                 "od_shares_reported": od_shares,
                                 "P8_ddr_top_shares": ddr,
                                 "P8_evidence_missing": p8_miss,
                                 "P9_evidence_missing": p9_miss},
           "per_window": per_window,
           "thermal_by_condition": thermal,
           "correlations": correlations,
           "comparisons_made": len(correlations),
           "governor_verdict": gv,
           "standing_floor_w": STANDING_FLOOR_W,
           "standing_floor_design": "#60's two-pass design (u_repeat), "
                                    "confirmed by #67; one arm compared with "
                                    "itself earns no floor between arms",
           "labels": {
               "mean_power_w": "boundary 3, whole-device at the board DC "
                               "input as wired; host-integrated from FNB58 "
                               "samples",
               "floor_w": "max(u_a + u_b, 2*SD(d_b)/sqrt(n_blocks), "
                          "u_block), u_block = max(u_OD, u_PF); scatter "
                          "term dropped below three valid blocks",
               "d_b_w": "mean(PF) - mean(OD): the manipulation's effect on "
                        "whole-device power, attributed to no subsystem",
               "correlations": "descriptive Spearman with n; no p-value",
               "causation": "an effect of the policy4 governor "
                            "manipulation at this n; frequency and "
                            "ondemand's own activity are not separated"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({**preds, "n_blocks": n,
                      "u_od_w": u_od, "u_pf_w": u_pf, "range_pf_w": r_pf,
                      "mean_d_b_w": mean_d, "floor_w": res["floor_w"],
                      "P6_reading": out["P6_separation"]["reading"],
                      "governor_verdict": gv}))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    wp = sub.add_parser("window")
    for flag in ("--log", "--marks", "--offsets", "--govlog", "--start-mark",
                 "--end-mark", "--out"):
        wp.add_argument(flag, required=True)
    wp.add_argument("--block", type=int, required=True)
    wp.add_argument("--position", type=int, required=True,
                    choices=(1, 2, 3, 4))
    wp.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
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
