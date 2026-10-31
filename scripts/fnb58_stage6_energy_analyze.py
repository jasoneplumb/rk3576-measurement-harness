#!/usr/bin/env python3
"""Stage 6 duty-cycled whole-device energy (issue #60): registered rules for
the FNB58 re-measurement of Stage 6's regimes
(docs/preregistration-kws-stage6-energy.md).

#56's registered machinery is inherited unchanged by importing
`fnb58_energy_analyze`: packet power, the 0.5 s gap rule, trapezoidal
integration, offset resolution, mark mapping, the 4.75 V rail statistic, and
the per-window relative budget 2*u_offset/T + gap fraction + CRC-bad
fraction. Inherited constants are GAP_S, MIN_COVERAGE, MAX_CRC_BAD_FRAC,
MAX_OFFSET_UNC_S, MAX_OFFSET_SPREAD_S and RAIL_MIN_V.

New here, and part of this registration (constants below):

- **600 s windows** (Stage 6's arm length), so WINDOW_BOUNDS_S is new.
- **A bracketing check.** The arm's own CLOCK_MONOTONIC span must contain
  both marks: `live_run.json`'s `monotonic_span_ns` for a pipeline arm, or
  the two `residency.py` snapshots for I0. Marks carry `monotonic_s` on the
  same board clock, so this needs no host mapping and no mid-window ssh.
- **A repeatability floor.** At 600 s the integration budget is ~0.05 %
  (~1.5 mW on a ~3 W device), which is *not* the limiting term on a
  cross-arm difference: session drift is. So
  `u_repeat = max over arms of |pass 1 - pass 2|`, and a difference counts
  as resolved only when it exceeds `max(u_a + u_b, u_repeat)`. The rule is
  registered here; the number comes from the measured passes.
- **The predictions P1-P7 and the closing rules of #60.**

  window --log L --marks M --offsets O --start-mark A --end-mark B
         --arm NAME --pass N --bracket F [F] --out W.json
  report --windows W.json [W.json ...] --stage6-report R.json --out REPORT.json
"""
import argparse
import json
from pathlib import Path

import fnb58_energy_analyze as fea

# --- registered constants (docs/preregistration-kws-stage6-energy.md) ------
WINDOW_BOUNDS_S = (580.0, 660.0)   # validity: nominal 600 s mark-to-mark
ARMS = ("I0", "A0", "B200", "C200", "B1000", "C1000")
IDLE_ARM = "I0"                    # no pipeline (idle reference)
BASELINE_ARM = "A0"                # no batching, 20 ms ALSA period
BATCHED_ARMS = ("B200", "C200", "B1000", "C1000")
P2_RAIL_MIN_FRAC = 0.99            # P2: fraction of samples >= fea.RAIL_MIN_V
P3_IDLE_REF_W = 2.9712             # P3: #56's E3 (docs/results-fnb58-energy.md)
P3_TOL_W = 0.15                    # P3: cross-session tolerance on I0
P4_PIPELINE_BAND_W = (0.20, 0.42)  # P4: A0 - I0, around #56's +0.3140 W
P5_NULL_BOUND_W = 0.10             # P5: |batched arm - A0|, the central null
# Pairs that must be ordered if any batched arm resolves against A0 (P6).
P6_ORDER = (("C1000", "C200"), ("C200", BASELINE_ARM),
            ("B1000", "B200"), ("B200", BASELINE_ARM),
            ("C200", "B200"), ("C1000", "B1000"))
# Stage 6's own predictions, re-evaluated over this session's runs by
# scripts/kws_stage6_analyze.py (P7). W1/W2 are vacuous here: this session
# runs no sub-experiment W, and its verdicts are disregarded as registered.
STAGE6_PREDICTIONS = ("P1_integrity", "P2_latency", "P3_evaluator_wakeups",
                      "P4_sai_dma_manipulation_check",
                      "P5_a72_busy_share_unchanged",
                      "P6_a72_cpu_sleep_share_unchanged",
                      "P7_a72_idle_entries_fall", "P8_npu_runtime_pm")
FNB58_56 = {"e1_w": 3.0031, "e2_w": 3.2852, "e3_w": 2.9712,
            "e2_minus_e3_w": 0.3140}   # docs/results-fnb58-energy.md


def bracket_span(paths):
    """Board CLOCK_MONOTONIC [start, end] ns of the arm's own activity.

    One file carrying `monotonic_span_ns` (live_eval.py's live_run.json), or
    two carrying `monotonic_ns` (residency.py snapshots, the I0 arm). Returns
    None when no file supplies a monotonic instant: the window then reports
    unbracketed and invalid, never a crash.
    """
    ns = []
    for path in paths or ():
        try:
            rec = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec.get("monotonic_span_ns"), list):
            ns += [v for v in rec["monotonic_span_ns"] if isinstance(v, int)]
        elif isinstance(rec.get("monotonic_ns"), int):
            ns.append(rec["monotonic_ns"])
    return [min(ns), max(ns)] if len(ns) >= 2 else None


def window(args):
    packets, meta = fea.load_packets(args.log)
    marks = {}
    for line in Path(args.marks).read_text().splitlines():
        rec = json.loads(line)
        marks[rec["label"]] = rec
    off = fea.resolve_offset(json.loads(Path(args.offsets).read_text()))

    marks_present = args.start_mark in marks and args.end_mark in marks
    if marks_present and off["offset_s"] is not None:
        shift = int(off["offset_s"] * 1e9)
        t0 = fea.utc_ns(marks[args.start_mark]["utc"]) - shift
        t1 = fea.utc_ns(marks[args.end_mark]["utc"]) - shift
        T = (t1 - t0) / 1e9
        integ = fea.integrate(packets, t0, t1)
    else:
        # A missing mark is an invalid window, reported as such, never a crash.
        T = 0.0
        integ = {"energy_j": 0.0, "covered_s": 0.0, "gap_s": 0.0,
                 "packets": 0, "crc_bad_packets": 0, "samples": 0,
                 "v_min": None, "v_ge_frac": None}

    span = bracket_span(args.bracket)
    if marks_present and span is not None:
        bracket_ok = (span[0] <= marks[args.start_mark]["monotonic_s"] * 1e9
                      and span[1] >= marks[args.end_mark]["monotonic_s"] * 1e9)
    else:
        bracket_ok = False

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
        # New in #60: the arm's own monotonic span must contain both marks,
        # which proves the condition covered the whole window without any
        # mid-window ssh to ask.
        "bracket_ok": bracket_ok,
    }
    out = {"arm": args.arm, "pass": args.pass_n, "start_mark": args.start_mark,
           "end_mark": args.end_mark, "window_s": T, "offset": off,
           "coverage": coverage, "crc_bad_fraction": crc_frac,
           "mean_power_w": mean_w,
           "energy_wh": (mean_w * T / 3600.0) if mean_w is not None else None,
           "rel_uncertainty": rel_u,
           "u_w": (mean_w * rel_u) if mean_w is not None else None,
           "v_min": integ["v_min"], "v_ge_frac": integ["v_ge_frac"],
           "samples": integ["samples"], "packets": integ["packets"],
           "crc_bad_packets": integ["crc_bad_packets"],
           "bracket_monotonic_ns": span,
           "marks_monotonic_s": [marks[m]["monotonic_s"] for m
                                 in (args.start_mark, args.end_mark)
                                 if m in marks],
           "integrity": {**checks, "valid": all(checks.values())},
           "labels": {"mean_power_w": "boundary 3, whole-device at the board "
                      "DC input as wired; host-integrated from FNB58 samples",
                      "energy_wh": "mean power x window length; gaps are "
                      "budget, never filled"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"arm": out["arm"], "pass": out["pass"],
                      "mean_power_w": out["mean_power_w"],
                      "window_s": out["window_s"],
                      "coverage": out["coverage"],
                      "rel_uncertainty": out["rel_uncertainty"],
                      "valid": out["integrity"]["valid"]}))


def aggregate(windows):
    """Per-arm mean power over its valid windows.

    An arm's uncertainty is the worst of its windows' absolute budgets
    (worst-case, as #56 registered for increments). `pass_diff` is the
    pass-to-pass difference when both passes are valid — the repeatability
    evidence, not an error bar on the mean.
    """
    arms = {}
    for arm in ARMS:
        mine = [w for w in windows if w["arm"] == arm]
        valid = [w for w in mine if w["integrity"]["valid"]]
        by_pass = {w["pass"]: w["mean_power_w"] for w in valid}
        diff = (by_pass[1] - by_pass[2]
                if 1 in by_pass and 2 in by_pass else None)
        arms[arm] = {
            "windows": len(mine), "valid_windows": len(valid),
            "mean_power_w": (sum(w["mean_power_w"] for w in valid)
                             / len(valid)) if valid else None,
            "u_w": max((w["u_w"] for w in valid), default=None),
            "per_pass_w": by_pass, "pass_diff_w": diff,
        }
    return arms


def repeat_floor(arms):
    """u_repeat: the largest same-arm pass-to-pass difference measured.

    Registered as the floor on any cross-arm difference, because at 600 s the
    integration budget (~1.5 mW) is far below what one session's drift can
    move. None when no arm has two valid windows — then the floor falls back
    to the summed budgets alone, and the results document must say so.
    """
    diffs = {a: abs(v["pass_diff_w"]) for a, v in arms.items()
             if v["pass_diff_w"] is not None}
    if not diffs:
        return {"u_repeat_w": None, "from_arm": None, "per_arm_w": {}}
    worst = max(diffs, key=diffs.get)
    return {"u_repeat_w": diffs[worst], "from_arm": worst,
            "per_arm_w": diffs}


def compare(arms, a, b, u_repeat):
    """arm a minus arm b, resolved against max(u_a + u_b, u_repeat)."""
    pa, pb = arms[a]["mean_power_w"], arms[b]["mean_power_w"]
    ua, ub = arms[a]["u_w"], arms[b]["u_w"]
    if None in (pa, pb, ua, ub):
        return {"delta_w": None, "budget_w": None, "floor_w": None,
                "resolved": False}
    budget = ua + ub
    floor = max(budget, u_repeat or 0.0)
    d = pa - pb
    return {"delta_w": d, "budget_w": budget, "floor_w": floor,
            "resolved": abs(d) > floor}


def report(args):
    windows = [json.loads(Path(p).read_text()) for p in args.windows]
    arms = aggregate(windows)
    rep = repeat_floor(arms)
    u_repeat = rep["u_repeat_w"]

    inc = {f"{a}_minus_{BASELINE_ARM}": compare(arms, a, BASELINE_ARM,
                                                u_repeat)
           for a in BATCHED_ARMS}
    inc[f"{BASELINE_ARM}_minus_{IDLE_ARM}"] = compare(
        arms, BASELINE_ARM, IDLE_ARM, u_repeat)
    for a in BATCHED_ARMS:
        inc[f"{a}_minus_{IDLE_ARM}"] = compare(arms, a, IDLE_ARM, u_repeat)

    vs_a0 = [inc[f"{a}_minus_{BASELINE_ARM}"] for a in BATCHED_ARMS]
    have_all = all(x["delta_w"] is not None for x in vs_a0)
    # The informative bound either way: no batched arm differs from A0 by
    # more than this. For an unresolved arm the bound is its floor, not its
    # point estimate.
    bound_w = (max(max(abs(x["delta_w"]), x["floor_w"]) for x in vs_a0)
               if have_all else None)
    resolved = [a for a in BATCHED_ARMS
                if inc[f"{a}_minus_{BASELINE_ARM}"]["resolved"]]

    # P1: every attempted window valid, and every arm represented.
    p1 = (bool(windows) and all(w["integrity"]["valid"] for w in windows)
          and all(arms[a]["valid_windows"] >= 1 for a in ARMS))
    # P2: the rail held in every window.
    rails = [w["v_ge_frac"] for w in windows]
    p2 = bool(rails) and all(v is not None and v >= P2_RAIL_MIN_FRAC
                             for v in rails)
    # P3: the idle reference agrees with #56's E3 across boots.
    i0 = arms[IDLE_ARM]["mean_power_w"]
    p3 = i0 is not None and abs(i0 - P3_IDLE_REF_W) <= P3_TOL_W
    # P4: the continuous pipeline's increment reproduces #56's.
    pipe = inc[f"{BASELINE_ARM}_minus_{IDLE_ARM}"]
    p4 = (pipe["delta_w"] is not None and pipe["resolved"]
          and P4_PIPELINE_BAND_W[0] <= pipe["delta_w"]
          <= P4_PIPELINE_BAND_W[1])
    # P5 (central): batching moves whole-device power by at most the bound.
    p5 = have_all and all(abs(x["delta_w"]) <= P5_NULL_BOUND_W for x in vs_a0)
    # P6: shape, and only if something resolved. Registered as VACUOUS
    # otherwise, so a null does not collect a free PASS.
    if not have_all:
        p6, p6_detail = "FAIL", "evidence missing"
    elif not resolved:
        p6, p6_detail = "VACUOUS", "no batched arm resolves against A0"
    else:
        bad = [f"{lo}>{hi}" for lo, hi in P6_ORDER
               if arms[lo]["mean_power_w"] is None
               or arms[hi]["mean_power_w"] is None
               or arms[lo]["mean_power_w"] > arms[hi]["mean_power_w"]]
        p6 = "PASS" if not bad else "FAIL"
        p6_detail = {"resolved_arms": resolved, "violations": bad}
    # P7: Stage 6's own predictions reproduce over this session's runs.
    s6 = {}
    if args.stage6_report:
        try:
            s6 = (json.loads(Path(args.stage6_report).read_text())
                  .get("predictions") or {})
        except (OSError, ValueError):
            s6 = {}
    p7 = bool(s6) and all(s6.get(k, {}).get("result") == "PASS"
                          for k in STAGE6_PREDICTIONS)

    preds = {"P1_windows_valid": "PASS" if p1 else "FAIL",
             "P2_rail_held": "PASS" if p2 else "FAIL",
             "P3_idle_consistent_with_56": "PASS" if p3 else "FAIL",
             "P4_pipeline_increment_reproduces": "PASS" if p4 else "FAIL",
             "P5_batching_null_bounded": "PASS" if p5 else "FAIL",
             "P6_savings_ordered": p6,
             "P7_stage6_regimes_reproduce": "PASS" if p7 else "FAIL"}

    if not have_all:
        verdict = "not_resolved"
    elif not resolved:
        verdict = "no"
    elif all(inc[f"{a}_minus_{BASELINE_ARM}"]["delta_w"] < 0
             for a in resolved):
        verdict = "yes"
    else:
        verdict = "costs"

    out = {"windows": windows, "arms": arms, "repeatability": rep,
           "increments": inc,
           "resolution": {"smallest_resolvable_difference_w":
                          max((x["floor_w"] for x in vs_a0
                               if x["floor_w"] is not None), default=None),
                          "u_repeat_w": u_repeat,
                          "resolved_batched_arms": resolved},
           "predictions": preds, "stage6_predictions": s6,
           "fnb58_56_reference": FNB58_56,
           "batching_saves_power": verdict,
           "no_difference_larger_than_w": bound_w,
           "question_answered": p1 and p2 and have_all,
           "labels": {"mean_power_w": "boundary 3, whole-device at the board "
                      "DC input as wired; host-integrated from FNB58 samples",
                      "increments": "derived; resolved only above "
                      "max(summed budgets, u_repeat)",
                      "no_difference_larger_than_w": "bound on |batched arm "
                      "- A0|; the floor where an arm is unresolved"}}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for arm in ARMS:
        v = arms[arm]
        if v["mean_power_w"] is None:
            print(f"{arm:<6} no valid window ({v['windows']} attempted)")
            continue
        d = inc.get(f"{arm}_minus_{IDLE_ARM}", {}).get("delta_w")
        print(f"{arm:<6} {v['mean_power_w']:.4f} W "
              f"+/- {v['u_w']:.4f} (n={v['valid_windows']}"
              f", pass diff {v['pass_diff_w']}"
              f"{f', vs {IDLE_ARM} {d:+.4f} W' if d is not None else ''})")
    print(json.dumps({**preds, "batching_saves_power": verdict,
                      "no_difference_larger_than_w": bound_w,
                      "u_repeat_w": u_repeat,
                      "question_answered": out["question_answered"]}))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    wp = sub.add_parser("window")
    for flag in ("--log", "--marks", "--offsets", "--start-mark",
                 "--end-mark", "--arm", "--out"):
        wp.add_argument(flag, required=True)
    wp.add_argument("--pass", dest="pass_n", type=int, required=True)
    wp.add_argument("--bracket", nargs="+", required=True,
                    help="live_run.json, or I0's two residency snapshots")
    wp.set_defaults(func=window)
    rp = sub.add_parser("report")
    rp.add_argument("--windows", nargs="+", required=True)
    rp.add_argument("--stage6-report", required=False,
                    help="scripts/kws_stage6_analyze.py output (P7)")
    rp.add_argument("--out", required=True)
    rp.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
