#!/usr/bin/env python3
"""Correlation study over #60's existing evidence (issue #67): nominate or
eliminate candidate sources of the 1.7-27.3 mW same-arm session drift that
sets the boundary-3 resolution floor.

**No board time, no new measurement, no new registered rule.** #60's floor
`max(u_a + u_b, u_repeat)` (docs/preregistration-kws-stage6-energy.md) stands
unchanged; this script explains nothing away, it only asks which candidates
the recorded evidence can still support.

Inputs (the #60 evidence subset, host-only and gitignored):

  report.json            the registered report: per-window mean power, per-arm
                         pass differences, u_repeat, increments, P1-P7
  descriptive_stats.json per-window power percentiles and the >=3.5 W /
                         >=4.0 W sample fractions (same interval as the power)
  runs/p<N>_<arm>/       live_run.json (pipeline arms) or residency_delta.json
                         (I0): cpuidle, cpufreq time-in-state, devfreq,
                         runtime PM, per-line interrupts
  marks.jsonl            every mark with monotonic_s and the cpufreq/devfreq
                         snapshot (used only to confirm governor identity)

What it claims
--------------
Per candidate covariate, one of three verdicts, assigned by the mechanical
rules in VERDICT_* below:

  UNTESTABLE  the quantity was never recorded per window (MISSING_COVARIATES)
  ELIMINATED  recorded per window and provably did not change between an
              arm's two passes, in every pair; a quantity that does not vary
              cannot account for one that does
  SURVIVES    recorded per window and did vary; this evidence cannot
              discriminate further, so it must be instrumented or controlled

What it does NOT claim
----------------------
- **No cause.** n = 12 windows / 6 same-arm pairs against ~20 covariates.
  SURVIVES means "not eliminated", never "responsible".
- **No subsystem attribution.** Power is boundary 3, whole-device at the
  board DC input as wired; boundaries 1-2 remain NOT measured. No covariate
  is converted into watts for any component.
- **No significance test.** Sign agreement and Spearman rho are printed as
  descriptive shape with n attached; no p-value is computed, because at
  n = 6 pairs over this many covariates a bare p-value is uninformative.

  --evidence DIR   the #60 evidence subset
  --out FILE       the JSON report
"""
import argparse
import json
from pathlib import Path

# --- constants ------------------------------------------------------------
ARMS = ("I0", "A0", "B200", "C200", "B1000", "C1000")
PASSES = (1, 2)
# Delta convention throughout: pass 2 - pass 1 (the sign #67's table uses).
# report.json's `pass_diff_w` is pass 1 - pass 2, hence the negation.
PASS_DIFF_SIGN = -1.0
SELF_CHECK_TOL_W = 1e-12       # the self-check reproduces, it does not round
# A covariate counts as unvarying only when every pair's delta is exactly
# zero; anything else is reported as varying, however small.
VERDICT_ELIMINATED_MAX_ABS_DELTA = 0.0
# Two arms whose pass-to-pass gaps agree this closely are a matched pair for
# the monotone-session-time test.
MATCHED_GAP_TOL_S = 120.0
# The threshold at which #60's descriptive script recorded the upper-tail
# sample fraction. Not a registered rule; reused so the tail decomposition
# uses the statistic that already exists.
TAIL_W = 4.0
A72_POLICY, A53_POLICY = "policy4", "policy0"
NO_CAUSE_NOTE = ("n = 12 windows / 6 same-arm pairs: this study cannot "
                 "identify a cause of the drift, only nominate or eliminate "
                 "candidates")

# Quantities #67 names as candidates that no per-window record exists for.
# Each is a requirement for the next session, not a finding about the drift.
MISSING_COVARIATES = {
    "thermal_zone_temp_c": (
        "thermal zones were read before and after the session only; no "
        "per-window temperature exists in the evidence"),
    "wifi_traffic_bytes": (
        "no network-interface byte or packet counter is recorded in any "
        "residency snapshot"),
    "wifi_irq_per_s": (
        "no interrupt line in the recorded per-line table carries a "
        "network or SDIO descriptor, so Wi-Fi raises nothing the counters "
        "see"),
    "spike_event_times": (
        "the >=4.0 W sample fraction is computed from the power samples "
        "themselves; no independent per-spike trigger or timestamp was "
        "recorded, so the spikes cannot be treated as an exogenous "
        "covariate"),
    "ambient_temp_c": (
        "bench ambient was not logged; only the meter's own internal "
        "temperature (29.6-30.9 C) is in the capture"),
}

# Per-candidate notes carried into the report, so a one-word rollup is
# never read without the qualification that earned it.
CANDIDATE_NOTES = {
    "1_governors": ("CPU time-in-state and DDR devfreq vary between an arm's "
                    "two passes; NPU, GPU and VOP devfreq are pinned to one "
                    "operating point in all 12 windows"),
    "2_spikes": ("the >=4.0 W fraction is derived from the power samples, so "
                 "it decomposes the response rather than explaining it; the "
                 "spikes' source is still NOT identified (#56)"),
    "3_session_time": ("rolled up from the structural test, not from the "
                       "covariate: a monotone function of elapsed session "
                       "time is refuted by matched gaps moving oppositely. "
                       "Time-varying effects in general are NOT eliminated"),
    "4_thermal": ("zone temperature is untestable (sampled per session, not "
                  "per window). The only per-window thermal-adjacent signal "
                  "is the rockchip_thermal trip interrupt, which fired in "
                  "2 of 12 windows"),
    "5_wifi": ("nothing per window: no network counter and no network or "
               "SDIO interrupt line in the recorded table"),
    "6_other_per_window": ("the residency and interrupt covariates Stage 6 "
                           "already records; all vary between passes and "
                           "none is eliminated at this n"),
}

# covariate -> the #67 candidate it belongs to.
CANDIDATES = {
    "1_governors": ("a72_mean_khz", "a72_min_khz_share", "a72_max_khz_share",
                    "a72_transitions_per_s", "a53_mean_khz",
                    "a53_min_khz_share", "a53_transitions_per_s",
                    "dmc_mean_mhz", "dmc_transitions", "npu_devfreq_mean_mhz",
                    "gpu_devfreq_mean_mhz", "vop_devfreq_mean_mhz"),
    "2_spikes": ("ge_4_0_frac", "ge_3_5_frac", "spike_event_times"),
    "3_session_time": ("window_start_s",),
    "4_thermal": ("thermal_irq_per_s", "thermal_zone_temp_c",
                  "ambient_temp_c"),
    "5_wifi": ("wifi_traffic_bytes", "wifi_irq_per_s"),
    "6_other_per_window": ("npu_active_share", "a72_busy_share",
                           "a72_cpu_sleep_share", "a72_idle_entries_per_s",
                           "irq_total_per_s", "ctxt_per_s", "mmc_irq_per_s",
                           "usb_irq_per_s"),
}


# --- small pure helpers ---------------------------------------------------

def load_json(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(ln) for ln in Path(path).read_text().splitlines()
            if ln.strip()]


def share_weighted_mean(table, scale=1.0):
    """Mean of a cpufreq/devfreq time-in-state table: sum(key * share).

    `table` maps a frequency string to {"delta", "share"}. Returns None for
    an absent or empty table rather than inventing a zero.
    """
    if not table:
        return None
    return sum(float(k) * (v.get("share") or 0.0)
               for k, v in table.items()) / scale


def none_or_float(value):
    """A recorded count as a float; None stays None.

    An absent policy or devfreq record (which `residency.py`'s delta allows)
    must not become a zero: a never-recorded covariate has to reach
    `covariate_study` as None so it reports UNTESTABLE, not ELIMINATED.
    """
    return None if value is None else float(value)


def per_s(count, elapsed_s):
    """A recorded count as a rate; None when the count was not recorded."""
    if count is None or not elapsed_s:
        return None
    return count / elapsed_s


def irq_rate(interrupts, needle):
    """Summed per-second rate of every interrupt line whose descriptor
    contains `needle`. Zero when no line matches: an absent line in a delta
    means the line did not fire, which is a measurement, not a gap."""
    return sum(v.get("per_s") or 0.0 for v in interrupts.values()
               if needle in (v.get("desc") or ""))


def cluster_shares(cpuidle, cpus):
    """Mean busy share, mean named-state shares and summed entries/s over a
    cluster's CPUs. The scheduler moves pinned threads between cores, so only
    the cluster aggregate is comparable across runs (as Stage 6 found)."""
    rows = [cpuidle[c] for c in cpus if c in cpuidle]
    if not rows:
        return None
    by_name = {}
    for r in rows:
        for s in r["states"]:
            by_name.setdefault(s["name"], []).append(s.get("share") or 0.0)
    return {"busy_share": sum(r["busy_share"] for r in rows) / len(rows),
            "state_share": {k: sum(v) / len(v) for k, v in by_name.items()},
            "entries_per_s": sum(r["entries_per_s"] for r in rows)}


def residency_delta(evidence, arm, pass_n):
    """The run's residency delta. Pipeline arms carry it inside
    live_run.json; I0 is a bracketed sleep and carries it standalone."""
    d = Path(evidence) / "runs" / f"p{pass_n}_{arm}"
    standalone = d / "residency_delta.json"
    if standalone.exists():
        return load_json(standalone)
    return load_json(d / "live_run.json")["residency_delta"]


def covariates(delta, stats):
    """Every per-window covariate this evidence supports, from one run's
    residency delta and that window's power-sample descriptives."""
    pol4 = delta["cpufreq"].get(A72_POLICY, {})
    pol0 = delta["cpufreq"].get(A53_POLICY, {})
    dev = delta["devfreq"]
    npu_dev = next((v for k, v in dev.items() if k.endswith(".npu")), {})
    gpu_dev = next((v for k, v in dev.items() if k.endswith(".gpu")), {})
    vop_dev = next((v for k, v in dev.items() if k.endswith(".vop")), {})
    npu_pm = next((v for k, v in delta["runtime_pm"].items()
                   if k.endswith(".npu")), None)
    a72 = cluster_shares(delta["cpuidle"], ("cpu4", "cpu5", "cpu6", "cpu7"))
    irq = delta["interrupts"]
    elapsed = delta["elapsed_s"]
    khz4 = pol4.get("khz", {})
    return {
        "a72_mean_khz": share_weighted_mean(khz4),
        "a72_min_khz_share": (khz4.get("408000") or {}).get("share"),
        "a72_max_khz_share": (khz4.get("2208000") or {}).get("share"),
        "a72_transitions_per_s": per_s(pol4.get("transitions"), elapsed),
        "a53_mean_khz": share_weighted_mean(pol0.get("khz", {})),
        "a53_min_khz_share": ((pol0.get("khz", {}).get("408000") or {})
                              .get("share")),
        "a53_transitions_per_s": per_s(pol0.get("transitions"), elapsed),
        "dmc_mean_mhz": share_weighted_mean(dev.get("dmc", {}).get("hz", {}),
                                            scale=1e6),
        "dmc_transitions": none_or_float(
            dev.get("dmc", {}).get("transitions")),
        "npu_devfreq_mean_mhz": share_weighted_mean(npu_dev.get("hz", {}),
                                                    scale=1e6),
        "gpu_devfreq_mean_mhz": share_weighted_mean(gpu_dev.get("hz", {}),
                                                    scale=1e6),
        "vop_devfreq_mean_mhz": share_weighted_mean(vop_dev.get("hz", {}),
                                                    scale=1e6),
        "npu_active_share": (npu_pm or {}).get("active_share"),
        "a72_busy_share": a72["busy_share"] if a72 else None,
        "a72_cpu_sleep_share": (a72["state_share"].get("cpu-sleep")
                                if a72 else None),
        "a72_idle_entries_per_s": a72["entries_per_s"] if a72 else None,
        "irq_total_per_s": delta["stat"]["intr"]["per_s"],
        "ctxt_per_s": delta["stat"]["ctxt"]["per_s"],
        "thermal_irq_per_s": irq_rate(irq, "rockchip_thermal"),
        "mmc_irq_per_s": irq_rate(irq, "dw-mci"),
        "usb_irq_per_s": irq_rate(irq, "xhci-hcd"),
        "ge_4_0_frac": stats.get("ge_4_0_frac"),
        "ge_3_5_frac": stats.get("ge_3_5_frac"),
        "counters_elapsed_s": elapsed,
    }


def interval_mw(pair):
    """An interval of watts as a compact milliwatt range, for the table.
    Values that round to zero print as 0.0, never as -0.0."""
    lo, hi = (0.0 if abs(v * 1e3) < 0.05 else v * 1e3 for v in pair)
    return f"[{lo:.1f}, {hi:.1f}]"


def ranks(values):
    """Ascending ranks with ties averaged."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = mean_rank
        i = j + 1
    return out


def spearman(xs, ys):
    """Rank correlation. Descriptive only: no p-value is computed, and at
    n = 6 pairs no value here distinguishes a pattern from chance."""
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else None


def sign_agreement(xs, ys):
    """Pairs where both deltas are non-zero and share a sign, over the pairs
    where both are non-zero."""
    both = [(a, b) for a, b in zip(xs, ys) if a and b]
    return {"agree": sum(1 for a, b in both if (a > 0) == (b > 0)),
            "n": len(both)}


def tail_bounds(s1, s2, delta_power_w):
    """Split one arm's pass-to-pass power change into the >=4.0 W tail and
    the rest of the distribution, as interval bounds.

    mean = (1-f)*mean_body + f*mean_tail, with mean_tail in [TAIL_W, p100]
    and the body below TAIL_W. Only the window's recorded fraction and max
    are used, so the bounds hold without the samples. This is arithmetic on
    the power distribution, not an attribution to any subsystem.
    """
    f1, f2 = s1["ge_4_0_frac"], s2["ge_4_0_frac"]
    t_lo = TAIL_W * f2 - s1["p100"] * f1
    t_hi = s2["p100"] * f2 - TAIL_W * f1
    return {"ge_4_0_frac": [f1, f2], "d_ge_4_0_frac": f2 - f1,
            "d_tail_term_w": [t_lo, t_hi],
            "d_body_term_w": [delta_power_w - t_hi, delta_power_w - t_lo],
            "d_power_w": delta_power_w, "n_packets": [s1["n"], s2["n"]]}


# --- the study ------------------------------------------------------------

def valid_windows(report):
    """The report's windows that passed #60's registered integrity checks,
    one per (arm, pass).

    Upstream `fnb58_stage6_energy_analyze.aggregate()` restricts to valid
    windows before computing `pass_diff_w`, so this study must too, or a
    failed window would feed a covariate study the registered report never
    used. A repeated (arm, pass) is an ambiguity this script refuses to
    resolve silently: a re-run leaves two rows and only the operator knows
    which is the measurement.
    """
    out = {}
    for w in report["windows"]:
        if not (w.get("integrity") or {}).get("valid"):
            continue
        key = (w["arm"], w["pass"])
        if key in out:
            raise ValueError(f"two valid windows for {key[0]} pass {key[1]}; "
                             "the evidence is ambiguous, not averaged here")
        out[key] = w
    return list(out.values())


def self_check(report, windows):
    """Reproduce the registered per-arm pass differences and u_repeat from
    the per-window mean powers. A mismatch means this script is wrong; the
    registered report is not adjusted to agree with it."""
    rows, worst = {}, (None, -1.0)
    for arm in ARMS:
        have = all((arm, p) in windows for p in PASSES)
        mine = (windows[(arm, 2)]["mean_power_w"]
                - windows[(arm, 1)]["mean_power_w"]) if have else None
        reg = report["arms"][arm]["pass_diff_w"]
        reg_signed = PASS_DIFF_SIGN * reg if reg is not None else None
        ok = (mine is not None and reg_signed is not None
              and abs(mine - reg_signed) <= SELF_CHECK_TOL_W)
        rows[arm] = {"recomputed_d_power_w": mine,
                     "registered_d_power_w": reg_signed, "agrees": ok}
        if mine is not None and abs(mine) > worst[1]:
            worst = (arm, abs(mine))
    reg_u = report["repeatability"]["u_repeat_w"]
    return {"per_arm": rows, "recomputed_u_repeat_w": worst[1],
            "u_repeat_from_arm": worst[0], "registered_u_repeat_w": reg_u,
            "u_repeat_agrees": abs(worst[1] - reg_u) <= SELF_CHECK_TOL_W,
            "passes": (all(r["agrees"] for r in rows.values())
                       and abs(worst[1] - reg_u) <= SELF_CHECK_TOL_W),
            "n_windows": len(windows), "n_pairs": sum(
                1 for r in rows.values() if r["recomputed_d_power_w"]
                is not None)}


def monotone_session_time(pairs):
    """Structural test of the one candidate that a monotone model makes a
    falsifiable prediction about: if the drift were a function of elapsed
    session time, two arms whose passes are the same distance apart would
    move the same way. Matched gaps with opposite-sign power deltas refute
    that, independently of n."""
    matched, refuted = [], False
    names = sorted(pairs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ga, gb = pairs[a]["gap_s"], pairs[b]["gap_s"]
            if abs(ga - gb) > MATCHED_GAP_TOL_S:
                continue
            da, db = pairs[a]["d_power_w"], pairs[b]["d_power_w"]
            opposed = (da > 0) != (db > 0)
            matched.append({"arms": [a, b], "gap_s": [ga, gb],
                            "d_power_w": [da, db],
                            "spread_w": abs(da - db),
                            "opposite_sign": opposed})
            refuted = refuted or opposed
    gaps = [pairs[a]["gap_s"] for a in names]
    deltas = [pairs[a]["d_power_w"] for a in names]
    return {
        "matched_gap_tol_s": MATCHED_GAP_TOL_S,
        "matched_pairs": matched,
        "signs": {a: ("higher" if pairs[a]["d_power_w"] > 0 else "lower")
                  for a in names},
        "n_higher_in_later_pass": sum(1 for d in deltas if d > 0),
        "n_pairs": len(names),
        "mean_d_power_w": sum(deltas) / len(deltas) if deltas else None,
        "spearman_gap_vs_abs_d_power": spearman(gaps, [abs(d)
                                                       for d in deltas]),
        "spearman_gap_vs_d_power": spearman(gaps, deltas),
        "monotone_model_refuted": refuted,
    }


def rollup(verdicts):
    """One candidate's verdict from its covariates', in strict precedence.

    A candidate is ELIMINATED only when **every** quantity it names was
    testable and none varied. One untestable member is enough to block
    elimination: untestable is not evidence of absence, and a candidate
    whose direct quantities were never recorded must not be retired because
    a proxy happened to hold still.
    """
    vs = set(verdicts)
    if not vs:
        return "UNTESTABLE"
    if "SURVIVES" in vs:
        return "SURVIVES"
    if "UNTESTABLE" in vs:
        return "UNTESTABLE"
    return "ELIMINATED"


def covariate_study(per_window, pairs, name):
    """One covariate against the power deltas, over the arms where both
    passes recorded it."""
    rows, dx, dy, arms = {}, [], [], []
    for arm in sorted(pairs):
        v1 = per_window[(arm, 1)]["covariates"].get(name)
        v2 = per_window[(arm, 2)]["covariates"].get(name)
        if v1 is None or v2 is None:
            rows[arm] = {"per_pass": [v1, v2], "delta": None}
            continue
        d = v2 - v1
        rows[arm] = {"per_pass": [v1, v2], "delta": d,
                     "d_power_w": pairs[arm]["d_power_w"]}
        dx.append(d)
        dy.append(pairs[arm]["d_power_w"])
        arms.append(arm)
    values = [per_window[k]["covariates"].get(name) for k in per_window]
    values = [v for v in values if v is not None]
    spread = (max(values) - min(values)) if values else None
    max_abs_delta = max((abs(d) for d in dx), default=None)
    if max_abs_delta is None:
        verdict = "UNTESTABLE"
        why = "recorded in no window pair"
    elif max_abs_delta <= VERDICT_ELIMINATED_MAX_ABS_DELTA:
        verdict = "ELIMINATED"
        why = ("identical in both passes of every arm (n = %d pairs), so it "
               "cannot account for a power difference that varies"
               % len(dx))
    else:
        verdict = "SURVIVES"
        why = ("varies between passes (max |delta| = %.6g over n = %d "
               "pairs); this evidence cannot discriminate further"
               % (max_abs_delta, len(dx)))
    return {"verdict": verdict, "why": why, "per_arm": rows,
            "n_windows": len(values), "n_pairs": len(dx),
            "across_window_min": min(values) if values else None,
            "across_window_max": max(values) if values else None,
            "across_window_spread": spread,
            "max_abs_pass_delta": max_abs_delta,
            "pass_delta_over_spread": (max_abs_delta / spread
                                       if spread else None),
            "sign_agreement_with_d_power": sign_agreement(dx, dy),
            "spearman_with_d_power": spearman(dx, dy),
            "arms": arms}


def build(evidence, out_path):
    ev = Path(evidence)
    report = load_json(ev / "report.json")
    stats = load_json(ev / "descriptive_stats.json")
    marks = jsonl(ev / "marks.jsonl")

    per_window = {}
    for w in valid_windows(report):
        key = (w["arm"], w["pass"])
        st = stats[f"{w['arm']}_p{w['pass']}"]
        delta = residency_delta(ev, w["arm"], w["pass"])
        per_window[key] = {
            "mean_power_w": w["mean_power_w"],
            "window_s": w["window_s"],
            "window_start_s": w["marks_monotonic_s"][0],
            "u_w": w["u_w"], "packets": w["packets"],
            "stats": st,
            "covariates": {**covariates(delta, st),
                           "window_start_s": w["marks_monotonic_s"][0]},
        }
    windows = {k: {"mean_power_w": v["mean_power_w"]}
               for k, v in per_window.items()}

    pairs = {}
    for arm in ARMS:
        if not all((arm, p) in per_window for p in PASSES):
            continue
        w1, w2 = per_window[(arm, 1)], per_window[(arm, 2)]
        pairs[arm] = {
            "d_power_w": w2["mean_power_w"] - w1["mean_power_w"],
            "gap_s": w2["window_start_s"] - w1["window_start_s"],
            "summed_budget_w": w1["u_w"] + w2["u_w"],
            "tail": tail_bounds(w1["stats"], w2["stats"],
                                w2["mean_power_w"] - w1["mean_power_w"]),
        }

    tested = [c for group in CANDIDATES.values() for c in group
              if c not in MISSING_COVARIATES]
    studies = {c: covariate_study(per_window, pairs, c) for c in tested}
    time_test = monotone_session_time(pairs)
    if "window_start_s" in studies and time_test["monotone_model_refuted"]:
        # Window start trivially varies, so the generic rule would report it
        # as surviving. The structural test is the stronger statement and
        # overrides it: see CANDIDATE_NOTES["3_session_time"].
        studies["window_start_s"].update(
            verdict="ELIMINATED",
            why=("as a monotone predictor: two arms whose passes are the "
                 "same distance apart (within %.0f s) moved in opposite "
                 "directions, so elapsed session time cannot be used as a "
                 "drift correction. Time-varying effects in general are NOT "
                 "eliminated" % MATCHED_GAP_TOL_S))
    for name, why in MISSING_COVARIATES.items():
        studies[name] = {"verdict": "UNTESTABLE", "why": why, "per_arm": {},
                         "n_windows": 0, "n_pairs": 0}

    verdicts = {}
    for group, members in CANDIDATES.items():
        if group == "3_session_time":
            # The one candidate with a falsifiable structural prediction:
            # matched gaps moving opposite ways refute a monotone model.
            roll = ("ELIMINATED" if time_test["monotone_model_refuted"]
                    else "SURVIVES")
        else:
            roll = rollup([studies[m]["verdict"] for m in members])
        verdicts[group] = {
            "verdict": roll,
            "note": CANDIDATE_NOTES[group],
            "covariates": {m: studies[m]["verdict"] for m in members},
        }

    # Every covariate x power-delta comparison this script performed, plus
    # the two rank statistics of the session-time test. Reported so the
    # multiplicity is on the record rather than implied.
    n_comparisons = sum(1 for c in tested if studies[c]["n_pairs"] > 0) * 2 + 2

    out = {
        "question": ("what produces the 1.7-27.3 mW same-arm session drift "
                     "(#67); correlation over #60's existing evidence only"),
        "no_cause_note": NO_CAUSE_NOTE,
        "delta_convention": "pass 2 - pass 1, per arm",
        "self_check": self_check(report, windows),
        "pairs": pairs,
        "session_time_test": time_test,
        "candidate_verdicts": verdicts,
        "covariates": studies,
        "missing_covariates": MISSING_COVARIATES,
        "comparisons_made": n_comparisons,
        "interval_note": {
            "power_window_s": [min(v["window_s"] for v in
                                   per_window.values()),
                               max(v["window_s"] for v in
                                   per_window.values())],
            "counters_elapsed_s": [
                min(v["covariates"]["counters_elapsed_s"]
                    for v in per_window.values()),
                max(v["covariates"]["counters_elapsed_s"]
                    for v in per_window.values())],
            "note": ("the residency counters span the arm's whole 720 s run "
                     "and contain the 600 s power window; the covariate "
                     "interval is therefore wider than the response "
                     "interval, which this study does not correct for"),
        },
        "governors_recorded_at_marks": sorted({
            f"{pol}:{snap['governor']}" for m in marks
            for pol, snap in (m.get("cpufreq") or {}).items()}),
        "labels": {
            "mean_power_w": ("boundary 3, whole-device at the board DC input "
                             "as wired; host-integrated from FNB58 samples"),
            "d_power_w": ("within-arm pass 2 - pass 1 difference of that "
                          "boundary-3 mean; the drift this study examines"),
            "covariates": ("per-window counters; none is converted to watts "
                           "and none is attributed to a subsystem - "
                           "boundaries 1-2 remain NOT measured"),
        },
    }
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    return out


# --- stdout ---------------------------------------------------------------

def show(out):
    sc = out["self_check"]
    print(f"self-check: u_repeat recomputed {sc['recomputed_u_repeat_w']:.6f} "
          f"W from {sc['u_repeat_from_arm']} vs registered "
          f"{sc['registered_u_repeat_w']:.6f} W -> "
          f"{'OK' if sc['passes'] else 'MISMATCH (this script is wrong)'} "
          f"(n = {sc['n_windows']} windows, {sc['n_pairs']} pairs)")
    print(f"\n{out['no_cause_note']}\n")

    print(f"{'arm':<7}{'d power mW':>12}{'gap s':>8}{'budget mW':>11}"
          f"{'d >=4.0W pp':>13}{'tail mW':>18}{'body mW':>18}")
    for arm, p in out["pairs"].items():
        t = p["tail"]
        tail = interval_mw(t["d_tail_term_w"])
        body = interval_mw(t["d_body_term_w"])
        print(f"{arm:<7}{p['d_power_w'] * 1e3:>12.1f}{p['gap_s']:>8.0f}"
              f"{p['summed_budget_w'] * 1e3:>11.2f}"
              f"{t['d_ge_4_0_frac'] * 100:>13.3f}{tail:>18}{body:>18}")
    print(f"n = {len(out['pairs'])} same-arm pairs; tail/body are bounds on "
          f"the >=4.0 W and sub-4.0 W parts of the same change")

    t = out["session_time_test"]
    rho = t["spearman_gap_vs_abs_d_power"]
    rho_s = "-" if rho is None else f"{rho:.2f}"
    print(f"\nsession time: {t['n_higher_in_later_pass']}/{t['n_pairs']} arms "
          f"read higher in the later pass, mean "
          f"{t['mean_d_power_w'] * 1e3:+.1f} mW; rho(gap, |d power|) = "
          f"{rho_s} (n = {t['n_pairs']} pairs)")
    for m in t["matched_pairs"]:
        print(f"  matched gap {m['arms'][0]}/{m['arms'][1]} "
              f"({m['gap_s'][0]:.0f} vs {m['gap_s'][1]:.0f} s): "
              f"{m['d_power_w'][0] * 1e3:+.1f} vs "
              f"{m['d_power_w'][1] * 1e3:+.1f} mW, spread "
              f"{m['spread_w'] * 1e3:.1f} mW, opposite sign="
              f"{m['opposite_sign']}")

    print(f"\n{'candidate':<22}{'verdict':<12}covariates")
    for group, v in out["candidate_verdicts"].items():
        print(f"{group:<22}{v['verdict']:<12}"
              + ", ".join(f"{k}={x[0]}" for k, x in v["covariates"].items()))

    print(f"\n{'covariate':<26}{'verdict':<12}{'n':>3} {'maxd/spread':>12}"
          f" {'signs':>7} {'rho':>7}")
    for name, s in out["covariates"].items():
        ratio = s.get("pass_delta_over_spread")
        rho = s.get("spearman_with_d_power")
        sa = s.get("sign_agreement_with_d_power") or {}
        ratio_s = "-" if ratio is None else f"{ratio:.3f}"
        rho_s = "-" if rho is None else f"{rho:.2f}"
        signs = f"{sa.get('agree', 0)}/{sa.get('n', 0)}"
        print(f"{name:<26}{s['verdict']:<12}{s['n_pairs']:>3} "
              f"{ratio_s:>12} {signs:>7} {rho_s:>7}")
    print(f"\ncomparisons made: {out['comparisons_made']} "
          f"(sign + rank per testable covariate, plus two for session time)."
          f" No p-value is reported; at this n a rank statistic is "
          f"descriptive shape, not evidence.")
    print(f"untestable from existing evidence: "
          f"{len(out['missing_covariates'])} quantities - "
          + ", ".join(sorted(out["missing_covariates"])))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--evidence", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = build(a.evidence, a.out)
    show(out)
    # A self-check failure means this script disagrees with the registered
    # report, so its tables are not to be read. The registered report is
    # never adjusted to agree with this one.
    return 0 if out["self_check"]["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
