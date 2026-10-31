# Duty-cycled whole-device energy — Stage 6's regimes via FNB58, 2026-10-31 (issue #60)

Pre-registered in `docs/preregistration-kws-stage6-energy.md` (commit 0ead7a4,
merged before any measured window). Twelve 600 s windows ran in Stage 6's
registered seeded order — six arms × two passes — on one boot of the board
(2026-10-30 23:40:24 UTC), inside a single continuous 10,034.7 s FNB58 capture
logged at 100 samples/s on the bench host. **All twelve windows are valid as
registered.** P1–P5 PASS; P6 and P7 FAIL, both as findings.

Power figures are **boundary 3, whole-device at the board DC input as wired;
host-integrated from FNB58 samples**. The operator-recorded chain for this
session is **supply → FNB58 → board**. Energy is mean power × window length;
gaps enter the budget and are never filled with data. Boundaries 1 and 2
(inference-only and per-subsystem energy) are NOT measured, **no difference
reported here is attributed to any subsystem**, and no figure is a
per-inference measurement.

## Headline

**Duty cycling the pipeline buys latency headroom and a large reduction in
wakeups, and it saves at most 38 mW of whole-device power — about 13 % of what
the pipeline itself costs.** Only the most aggressive arm's saving is
resolvable at all, and the limiting term is not the instrument but
session-to-session repeatability.

| Arm | Batching | Mean power | pass 1 / pass 2 | Δ vs A0 | Resolved? |
|---|---|---|---|---|---|
| I0 | no pipeline (idle ref) | **3.0201 ± 0.0016 W** | 3.0090 / 3.0312 | — | — |
| A0 | none (20 ms period) | **3.3079 ± 0.0017 W** | 3.3113 / 3.3044 | baseline | — |
| B200 | compute burst 200 ms | **3.2914 ± 0.0017 W** | 3.2803 / 3.3025 | −0.0165 W | no |
| C200 | ALSA period 200 ms | **3.3010 ± 0.0016 W** | 3.2944 / 3.3076 | −0.0068 W | no |
| B1000 | compute burst 1 s | **3.2821 ± 0.0018 W** | 3.2830 / 3.2813 | −0.0257 W | no |
| C1000 | ALSA period 1 s | **3.2696 ± 0.0018 W** | 3.2832 / 3.2559 | **−0.0383 W** | **yes** |

An arm's power is the mean of its two valid windows; its uncertainty is the
worse of their registered budgets. A difference counts as resolved only above
`max(u_a + u_b, u_repeat)` = **0.0273 W**, the registered floor.

- **`batching_saves_power: yes`** — one batched arm (C1000) resolves below A0.
- **The bound, either way: no batched arm differs from A0 by more than
  0.0383 W** (`no_difference_larger_than_w`), on a ~3.3 W device.
- **The pipeline's own cost:** A0 − I0 = **+0.2878 W, resolved**. C1000's
  saving is 13.3 % of it.
- **`question_answered: true`.**

Derived from the arms, labels as registered: continuous listening costs
**3.3079 Wh per hour**, and the most aggressively batched regime
**3.2696 Wh per hour** — a difference of 38.3 mWh per hour. These are average
power × duration, **not** per-inference measurements.

## Predictions

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| P1 | Every attempted window valid under the nine checks; every arm has a valid window | 12/12 valid; 2 per arm | **PASS** |
| P2 | ≥ 99 % of every window's samples ≥ 4.75 V | 100.000 % in all twelve; v_min 4.98812 V | **PASS** |
| P3 | \|power(I0) − 2.9712 W\| ≤ 0.15 W (#56's E3) | \|3.0201 − 2.9712\| = 0.0489 W | **PASS** |
| P4 | power(A0) − power(I0) ∈ [0.20, 0.42] W and resolved | +0.2878 W, 10.5× its floor | **PASS** |
| P5 | \|power(X) − power(A0)\| ≤ 0.10 W for every batched arm | max 0.0383 W (C1000) | **PASS** |
| P6 | *If* any batched arm resolves: savings ordered | C1000 resolved, so engaged; C200 (3.3010) > B200 (3.2914) | **FAIL** |
| P7 | Stage 6's P1–P8 all PASS over this session's runs | P1–P7 PASS; **P8 FAIL** (pass 1, C1000) | **FAIL** |

Stage 6's W1/W2 read FAIL in its analyzer's output because this session ran no
sub-experiment W. As registered in advance, those two verdicts are **vacuous
here and disregarded**; they are not part of P7's evidence.

## Windows as executed

Marks are `scripts/kws_stage5_board.sh mark <label>` on the board clock;
`scripts/host_board_clock_offset.py` probed board−host before and after every
window (both probes required, n = 2 each). Board `CLOCK_MONOTONIC` rises
continuously from 61,678.9 s to 70,613.6 s across all 24 marks — **one boot,
no reset**.

| Arm | Pass | Start mark (UTC) | End mark (UTC) | Length | Offset | u_offset | Spread |
|---|---|---|---|---|---|---|---|
| I0 | 1 | 16:48:23.347Z | 16:58:23.847Z | 600.501 s | +0.2068 s | 0.1394 s | 0.0309 s |
| B200 | 1 | 17:01:01.156Z | 17:11:01.603Z | 600.447 s | +0.2135 s | 0.1380 s | 0.0159 s |
| C1000 | 1 | 17:13:38.699Z | 17:23:39.225Z | 600.526 s | +0.1932 s | 0.1400 s | 0.0205 s |
| C200 | 1 | 17:26:16.461Z | 17:36:16.895Z | 600.434 s | +0.1759 s | 0.1395 s | 0.0096 s |
| A0 | 1 | 17:38:53.986Z | 17:48:54.540Z | 600.554 s | +0.1649 s | 0.1355 s | 0.0151 s |
| B1000 | 1 | 17:51:31.850Z | 18:01:32.253Z | 600.403 s | +0.1644 s | 0.1388 s | 0.0166 s |
| B200 | 2 | 18:04:09.615Z | 18:14:10.112Z | 600.497 s | +0.1825 s | 0.1428 s | 0.0582 s |
| C1000 | 2 | 18:16:47.490Z | 18:26:47.981Z | 600.491 s | +0.1999 s | 0.1396 s | 0.0132 s |
| B1000 | 2 | 18:29:25.080Z | 18:39:25.479Z | 600.399 s | +0.1960 s | 0.1397 s | 0.0004 s |
| I0 | 2 | 18:42:02.625Z | 18:52:03.110Z | 600.485 s | +0.1818 s | 0.1310 s | 0.0139 s |
| A0 | 2 | 18:54:40.076Z | 19:04:40.481Z | 600.406 s | +0.1749 s | 0.1374 s | 0.0103 s |
| C200 | 2 | 19:07:17.557Z | 19:17:18.082Z | 600.525 s | +0.1671 s | 0.1363 s | 0.0189 s |

Every window satisfied all nine registered validity checks: marks present,
logger stop record present, length within [580, 660] s, coverage ≥ 99 %,
CRC-bad ≤ 0.1 %, both offset probes present with uncertainty ≤ 0.5 s and
spread ≤ 0.5 s, and **the arm's own monotonic span containing both marks**.

**The scripted mark sequence worked.** Every window is 600.40–600.55 s
mark-to-mark: the end mark landed 0.40–0.55 s after its registered wait,
against the 201 s a hand-issued end mark cost in #56.

### Uncertainty budget, and why it is not the limit

The registered per-window budget is `2·u_offset/T + gap fraction + CRC-bad
fraction`. Clock alignment dominates; gaps contribute ~10 %; CRC contributes
nothing.

| Arm | Pass | 2·u_offset/T | gap fraction | CRC-bad | total | absolute | gap time |
|---|---|---|---|---|---|---|---|
| I0 | 1 | 0.046437 % | 0.007415 % | 0 | 0.053853 % | ± 0.00162 W | 0.045 s |
| I0 | 2 | 0.043643 % | 0.003972 % | 0 | 0.047614 % | ± 0.00144 W | 0.024 s |
| A0 | 1 | 0.045139 % | 0.004614 % | 0 | 0.049753 % | ± 0.00165 W | 0.028 s |
| A0 | 2 | 0.045776 % | 0.005072 % | 0 | 0.050848 % | ± 0.00168 W | 0.030 s |
| B200 | 1 | 0.045965 % | 0.006638 % | 0 | 0.052604 % | ± 0.00173 W | 0.040 s |
| B200 | 2 | 0.047556 % | 0.002996 % | 0 | 0.050552 % | ± 0.00167 W | 0.018 s |
| C200 | 1 | 0.046470 % | 0.001735 % | 0 | 0.048205 % | ± 0.00159 W | 0.010 s |
| C200 | 2 | 0.045403 % | 0.003288 % | 0 | 0.048691 % | ± 0.00161 W | 0.020 s |
| B1000 | 1 | 0.046220 % | 0.004186 % | 0 | 0.050406 % | ± 0.00165 W | 0.025 s |
| B1000 | 2 | 0.046522 % | 0.007003 % | 0 | 0.053524 % | ± 0.00176 W | 0.042 s |
| C1000 | 1 | 0.046632 % | 0.007175 % | 0 | 0.053806 % | ± 0.00177 W | 0.043 s |
| C1000 | 2 | 0.046488 % | 0.005121 % | 0 | 0.051609 % | ± 0.00168 W | 0.031 s |

Per-window budgets are **0.0476–0.0539 %**, i.e. ± 1.4–1.8 mW — matching the
~0.05 % the pre-registration predicted from #56's offset uncertainties at a
600 s window. A difference between two arms carries a summed budget of
**3.2–3.4 mW**.

**And that is not the resolution.** Same-arm pass-to-pass differences:

| Arm | \|pass 1 − pass 2\| |
|---|---|
| B1000 | 0.0017 W |
| A0 | 0.0068 W |
| C200 | 0.0132 W |
| B200 | 0.0222 W |
| I0 | 0.0222 W |
| **C1000** | **0.0273 W** ← `u_repeat` |

`u_repeat` = **0.0273 W, eight times the summed integration budget.** The
registered floor is therefore 0.0273 W for every cross-arm comparison, and it
is what the increments below are judged against.

### Energy and samples

Windows hold 180,154 packets / 720,616 samples with **0 CRC-bad packets**. The
whole session capture is 250,880 packets / 1,003,520 samples over 10,034.69 s
= 100.005 samples/s, also with **0 CRC-bad packets** and no meter wedge. Meter
internal temperature stayed within 29.6–30.9 °C.

| Arm | Pass | Energy (Wh) | Packets | Samples |
|---|---|---|---|---|
| I0 | 1 / 2 | 0.5019 / 0.5056 | 15,014 / 15,013 | 60,056 / 60,052 |
| A0 | 1 / 2 | 0.5524 / 0.5511 | 15,015 / 15,011 | 60,060 / 60,044 |
| B200 | 1 / 2 | 0.5471 / 0.5509 | 15,012 / 15,015 | 60,048 / 60,060 |
| C200 | 1 / 2 | 0.5495 / 0.5518 | 15,012 / 15,014 | 60,048 / 60,056 |
| B1000 | 1 / 2 | 0.5475 / 0.5472 | 15,011 / 15,011 | 60,044 / 60,044 |
| C1000 | 1 / 2 | 0.5477 / 0.5431 | 15,013 / 15,013 | 60,052 / 60,052 |

## Increments, judged against the registered floor

| Comparison | Δ | Summed budget | Floor | Resolved |
|---|---|---|---|---|
| **C1000 − A0** | **−0.0383 W** | 0.0034 W | 0.0273 W | **yes** |
| B1000 − A0 | −0.0257 W | 0.0034 W | 0.0273 W | no |
| B200 − A0 | −0.0165 W | 0.0034 W | 0.0273 W | no |
| C200 − A0 | −0.0068 W | 0.0033 W | 0.0273 W | no |
| **A0 − I0** | **+0.2878 W** | 0.0033 W | 0.0273 W | **yes** |
| B200 − I0 | +0.2713 W | 0.0033 W | 0.0273 W | yes |
| C200 − I0 | +0.2809 W | 0.0032 W | 0.0273 W | yes |
| B1000 − I0 | +0.2620 W | 0.0034 W | 0.0273 W | yes |
| C1000 − I0 | +0.2495 W | 0.0034 W | 0.0273 W | yes |

Had the integration budget been taken as the resolution, **all four** batched
arms would have read "resolved". Three of them are drift.

## Power beside Stage 6's counters

The counters come from each window's own residency delta, measured over the
same interval as its power — not from Stage 6's session.

| Arm | Pass | Power | A72 busy | A72 cpu-sleep | idle entries/s | interrupts/s | NPU active | L_sd median |
|---|---|---|---|---|---|---|---|---|
| I0 | 1 / 2 | 3.0090 / 3.0312 | 0.0105 / 0.0106 | 0.9880 / 0.9876 | 187 / 232 | 390 / 387 | 0.000 | — |
| A0 | 1 / 2 | 3.3113 / 3.3044 | 0.0472 / 0.0464 | 0.9487 / 0.9497 | 467 / 449 | 930 / 915 | 0.993 / 0.993 | 4.0 / 4.0 ms |
| B200 | 1 / 2 | 3.2803 / 3.3025 | 0.0438 / 0.0441 | 0.9523 / 0.9526 | 288 / 326 | 743 / 747 | 0.986 / 0.985 | 122.6 / 124.2 ms |
| C200 | 1 / 2 | 3.2944 / 3.3076 | 0.0436 / 0.0431 | 0.9530 / 0.9536 | 240 / 210 | 593 / 605 | 0.983 / 0.984 | 94.6 / 94.7 ms |
| B1000 | 1 / 2 | 3.2830 / 3.2813 | 0.0462 / 0.0467 | 0.9484 / 0.9473 | 277 / 311 | 697 / 730 | 0.917 / 0.927 | 596.7 / 594.0 ms |
| C1000 | 1 / 2 | 3.2832 / 3.2559 | 0.0448 / 0.0458 | 0.9501 / 0.9490 | 174 / 209 | 558 / 559 | 0.946 / 0.903 | 579.1 / 579.1 ms |

Stage 6's regimes reproduced closely: A72 busy 0.0431–0.0472 here against
Stage 6's 0.0432–0.0466; `cpu-sleep` 0.9473–0.9536 against 0.9487–0.9542;
A0 idle entries 449–467 against 461/409; C1000 174–209 against 176/213;
interrupts 915–930 (A0) → 558–559 (C1000) against 893 → 535–547; L_sd medians
within 4 ms of Stage 6's in every arm.

### Within-window power distribution (descriptive)

Per-packet power percentiles inside each window. These are distribution
statistics over the window; **no feature is aligned to a hop, a burst or an
ALSA period** — the registration claims no sub-second alignment.

| Arm | Pass | p5 | p50 | p95 | p99 | max | ≥ 3.5 W | ≥ 4.0 W |
|---|---|---|---|---|---|---|---|---|
| I0 | 1 | 2.908 | 3.004 | 3.127 | 3.214 | 4.140 | 0.11 % | 0.007 % |
| I0 | 2 | 2.942 | 3.026 | 3.140 | 3.239 | 3.908 | 0.12 % | 0.000 % |
| A0 | 1 | 3.160 | 3.289 | 3.502 | 3.595 | 4.388 | 5.24 % | 0.180 % |
| A0 | 2 | 3.151 | 3.284 | 3.493 | 3.602 | 4.683 | 4.25 % | 0.160 % |
| B200 | 1 | 3.087 | 3.222 | 3.679 | 3.824 | 4.485 | 14.09 % | 0.167 % |
| B200 | 2 | 3.109 | 3.248 | 3.657 | 3.828 | 4.381 | 15.52 % | 0.213 % |
| C200 | 1 | 3.102 | 3.228 | 3.703 | 3.825 | 4.540 | 18.07 % | 0.213 % |
| C200 | 2 | 3.124 | 3.237 | 3.750 | 3.864 | 4.458 | 17.32 % | 0.226 % |
| B1000 | 1 | 3.076 | 3.210 | 3.949 | 4.050 | 4.601 | 12.44 % | 2.585 % |
| B1000 | 2 | 3.068 | 3.206 | 3.938 | 4.049 | 4.571 | 13.16 % | 2.225 % |
| C1000 | 1 | 3.075 | 3.210 | 3.948 | 4.042 | 4.621 | 12.19 % | 2.351 % |
| C1000 | 2 | 3.048 | 3.182 | 3.890 | 4.000 | 4.449 | 13.65 % | 0.992 % |

Computed with a scratch descriptive script over the same capture; the
registered quantities come only from
`scripts/fnb58_stage6_energy_analyze.py`.

## Findings

1. **The limiting term is session drift, not the instrument — and registering
   that in advance is what kept this result honest.** The integration budget
   on a cross-arm difference is 3.2–3.4 mW, but same-arm pass-to-pass
   agreement is 1.7–27.3 mW, with `u_repeat` = **27.3 mW, eight times the
   budget**. Judged on the budget alone, all four batched arms would have read
   "resolved"; three of those apparent savings are drift. The pre-registration
   fixed the floor at `max(u_a + u_b, u_repeat)` before any window precisely
   so this could not be decided after seeing the numbers. **This is the
   methodological result of the experiment**, and it transfers to every future
   boundary-3 comparison across windows: #56's 0.015 % per-window budget is a
   statement about one window, not about a difference between two.

2. **The pass differences are not a thermal ramp, and their source is NOT
   identified.** Thermal zones rose from 49.0–53.6 °C before the session to
   54.5–57.3 °C after, but the pass differences do not follow session time:
   I0 (+22 mW), B200 (+22 mW) and C200 (+13 mW) read *higher* in their later
   pass, while A0 (−7 mW) and C1000 (−27 mW) read *lower*, and B1000 barely
   moved (−2 mW). So the residual is not a correctable monotone trend, which
   is why an empirical repeatability floor is the right instrument rather than
   a drift model.

3. **One regime's saving resolves: C1000, −38.3 mW (−1.16 % of whole-device
   power).** It is the only batched arm above the floor, and its sign is
   consistent across both passes (−28.0 mW in pass 1, −48.5 mW in pass 2),
   which the floor rule does not itself credit. B1000 at −25.7 mW sits just
   *under* the floor (0.0273 W) and is **not** resolved — a near-miss that
   should not be read as a saving.

4. **Duty cycling recovers at most ~13 % of the pipeline's own whole-device
   cost.** The pipeline costs +287.8 mW over idle (A0 − I0, resolved 10.5×
   over its floor, reproducing #56's +314.0 mW within this session's
   repeatability). The best batched arm gives back 38.3 mW of that. For a
   battery budget, duty cycling the *compute* is close to irrelevant on this
   SoC: capture and the always-on rest of the device dominate.

5. **The saving does not track wakeup count — it tracks batch interval — and
   this is NOT resolved.** C200 wakes *less* than B1000 (idle entries
   210–240 vs 277–311; interrupts 593–605 vs 697–730) yet saves less
   (−6.8 vs −25.7 mW). What orders the four arms is the batch interval: both
   1 s arms (−25.7, −38.3 mW) sit below both 200 ms arms (−16.5, −6.8 mW).
   With only one arm above the floor this pattern is **suggestive and
   explicitly unresolved**; it is the shape a follow-up would test.

6. **P6 FAIL: the registered ordering was a stronger prediction than this
   resolution can test.** C200 (3.3010 W) sits above B200 (3.2914 W), which
   inverts the registered `C200 ≤ B200`. The inversion is 9.6 mW — **2.8×
   below the floor**, so it is not a resolved counter-example to the ordering
   idea, but the registered rule compares mean powers directly and the rule
   stands as written. The honest conclusion is that the ordering question
   needs either more passes per arm or a within-session interleaved design;
   the prediction is recorded as failed, not reinterpreted.

7. **Batching reshapes the power distribution far more than it moves the
   mean.** Against A0, the 1 s arms drop the median by ~80 mW (3.284–3.289 →
   3.182–3.210 W) while raising p95 by ~440 mW (3.49–3.50 → 3.89–3.95 W), and
   the fraction of samples above 4.0 W rises from 0.16–0.18 % to 1.0–2.4 %.
   Stage 6 showed batching changes *how often* the cores and NPU wake without
   changing how much they work; this adds that it substantially changes the
   *shape* of the draw while barely changing its average. The practical
   consequence is that duty cycling trades a flatter profile for a peakier
   one at nearly constant energy — which matters to a supply or thermal
   budget even where it does not matter to a battery.

8. **#60's question 3 is answered as a bound, not an attribution.** The NPU's
   runtime-PM active share falls from 0.993 (A0) to 0.903–0.946 in the 1 s
   arms, and the only arm whose power resolves is a 1 s arm. But **nothing
   here attributes the 38.3 mW to the NPU**: boundary 2 is not measured and
   several things change together. Within C1000 the pass with more NPU suspend
   (active 0.903) drew less power (3.2559 W) than the pass with less (0.946,
   3.2832 W) — the same direction, from n = 2, and **not established**. So the
   NPU's occasional suspend remains, as Stage 6 found it, a measured ~3 ms
   latency cost whose energy effect is bounded below 38 mW at the whole-device
   boundary.

9. **P7 FAIL: Stage 6's P8 does not reproduce, by 0.003, in one pass.** Stage
   6's P1–P7 all PASS again over this session's twelve runs. P8 requires both
   1 s arms at or below A0 − 0.05 on NPU active share; in pass 1, C1000 read
   0.9460 against a threshold of 0.9429, missing by **0.0031**. In pass 2 it
   read 0.9030 and passes. The pre-registration anticipated this exact
   possibility ("Stage 6's P8 cleared its threshold by 0.002 in pass 2, so a
   marginal FAIL there is a live possibility") and fixed the consequence in
   advance: no power figure is invalidated, and the claim is narrowed from
   "Stage 6's regimes, reproduced" to **"the regimes as measured in this
   session"**. Every other residency, interrupt and latency figure reproduces
   within Stage 6's own pass-to-pass variation.

10. **Integrity is total, and the power figures attach to bit-identical
    work.** All ten pipeline runs captured 36,000 frames / 17,976 windows with
    **zero** adapter gap samples, overrun recoveries, queue overflows,
    discontinuities or write failures; every ALSA period/buffer was negotiated
    exactly as registered (320/3200, 3200/6400, 16000/32000) with the
    registered burst settings and a 1 MiB pipe in the B arms; and the offline
    recompute reproduced all **179,760** windows' logits bit for bit, with
    identical detector states and decisions. The arms therefore differ only in
    *when* each window was evaluated — which is what makes a power comparison
    between them meaningful.

11. **I0 reads 48.9 mW above #56's E3, inside P3's tolerance.** 3.0201 W here
    against 2.9712 W there (P3 allowed ± 150 mW). The two idle conditions are
    not identical: this session's I0 runs Stage 6's 10 s mixer guard inside
    every window and #56's E3 did not, the boot differs, and the board sat
    ~5 °C warmer. **No part of the 48.9 mW is attributed** to any of those.

## Deviations and disclosures

- **Tooling smoke** (allowed and pre-disclosed; not data). One logged
  interval, 16:34:40.909Z → 16:35:51.323Z, **70.414 s** mark-to-mark
  (`s6e_p0_A0_start`/`_end`), with bracketing offset probes (n = 2) and a real
  A0 arm, run through the analyzer's `window` subcommand. Its failing
  integrity checks were `window_length_ok` — by design, the registered
  [580, 660] s bound rejects a 70 s interval — and `stop_record_present`,
  because the single continuous session capture was still open at that point
  and the logger's stop record only lands when it is stopped. Everything else
  passed, including **`bracket_ok`**. Its mean power was 3.2017 W. **The smoke
  forced no tooling change, so nothing was committed between it and the first
  window, and the run commit is the pre-registration merge commit 0ead7a4.**
  Its arm's evidence was moved aside to
  `results_board_kws_stage6_energy_runs_smoke/` before the measured session so
  it could not enter `schedule.txt`.
- **Board housekeeping before the session.** Stage 6's leftover state dir
  blocks the registered board script, so `results_board_kws_stage6/` was moved
  to `results_board_kws_stage6_stage6archive/` before `prepare`. Its contents
  were already pulled to the host in Stage 6. No script was modified. This
  session's marks are appended to `results_board_kws_stage5/marks.jsonl`,
  which therefore holds Stage 5's, #56's and this session's marks plus both
  smokes'; this session's labels are unique (`s6e_*`).
- **A pre-existing `results_board_kws_stage5/stopped_units.txt` (98 bytes)
  was left in place.** It is #56's leftover; this session uses
  `kws_stage6_board.sh audio-stop`, which keeps its own record, so the stale
  file blocked nothing and was not touched.
- **ES8388 was card 1 this boot**, not card 2 as in Stage 6 and #56 — the
  reSpeaker USB array took card 0 and HDMI took card 2. All scripts resolve
  the card by name from `/proc/asound/cards`, so this changed nothing; it is
  recorded because it is per-boot enumeration, not configuration.
- **A scratch bench-side analysis loop was used.** The registered analyzer was
  invoked once per window plus once for the report — the same invocations #56
  ran three times by hand — driven by a scratch loop rather than typed twelve
  times. It changes no registered rule and computes nothing itself. The
  descriptive percentile table above likewise comes from a scratch script,
  labeled descriptive.
- **Registered in-window board activity, listed for completeness, not
  deviations:** the arm itself (pipeline or I0 sleep), the 10 s mixer guard,
  and the keeper ssh session holding the user audio units stopped — all
  present in every window, I0 included, as registered. `--save-pcm` wrote
  ~19 MB of audio per pipeline run during its window, in every pipeline arm
  and in none of the I0 windows, as in Stage 6.
- **Mark ssh sessions perturb the window edges**, as in Stage 5 and #56: each
  mark is an ssh login. Here the keeper session is held for the whole session,
  so no mark starts or tears down a `systemd --user` manager — the
  perturbation is the login itself, at the edges of a 600 s window.
- **Nothing else touched the board inside any window.** The session driver
  issues no ssh between a window's start and end marks; verified in the
  session log, where each window logs "600 s with no board ssh" between its
  two marks. Host-side monitoring read only local files.
- **No window failed validity and nothing was re-run.** The registered
  one-re-run-per-window exception for instrument/logging failure was not
  used. No arm failed to start, none left incomplete evidence, and the
  in-flight marker was clear at session end.
- **No meter wedge.** The meter enumerated before the session and again after
  it, and presence was only ever checked with `hid.enumerate()`.
- **No board power loss.** Despite two unexplained losses in the three days
  before (2026-10-29; 2026-10-30 22:28Z → 23:40Z), the board held one boot
  through the whole session: `uptime -s` read 2026-10-30 23:40:24 before and
  after, and the marks' `CLOCK_MONOTONIC` rises continuously. The registered
  truncation policy was not invoked.
- **The mixer guard changed no control**, across 988 checks.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured.** **Boundary 2
  (subsystem energy): NOT measured** (no rail sensing). No difference reported
  here is attributed to the CPU, the NPU, the DDR, the SD card, the audio
  codec or any other subsystem — including the 38.3 mW C1000 saving and the
  48.9 mW I0 offset against #56.
- **Per-inference energy: NOT measured.** The per-hour figures are average
  power × duration, nothing finer.
- Instrument absolute calibration: NOT characterized (manufacturer spec
  only). Meter self-consumption: NOT characterized — part of the boundary as
  wired.
- The meter's internal sample clock versus host time: not characterized
  beyond the shared per-packet host timestamps (four samples per packet,
  ~40 ms cadence). **No sub-second alignment is claimed**, so no feature of
  the within-window distribution is attributed to a particular hop, burst or
  ALSA period.
- **The ordering of savings across hop intervals: NOT resolved** (finding 5,
  P6 FAIL). Only one batched arm clears the floor.
- **The source of the 1.7–27.3 mW session drift: NOT identified** (finding 2).
- Thermal state: recorded as provenance, NOT controlled. Governors:
  uncontrolled, recorded at every mark.
- PSU conversion losses: excluded by the boundary definition (upstream of the
  meter).
- Detection accuracy: not re-measured. With the same windows and
  bit-identical logits, Stage 4's ledger carries over, as in Stage 6.
- Sub-experiment W (NPU wake-up): not re-run. The mechanism of the NPU's
  occasional short-gap suspends remains NOT established.
- The source of #56's ~1 A / 4.2–4.4 W spikes: still NOT identified; maxima of
  3.91–4.68 W appear in every window here, including both I0 windows.
- Hop intervals other than Stage 6's six regimes: not measured.

## Provenance

- **Code:** `main` at **0ead7a4** (the pre-registration merge commit) on both
  host and board; board tracked tree clean before and after the session, and
  every arm recorded `git_commit` 0ead7a4 with `git_dirty: false`. Host
  tracked tree clean (untracked `clones/`, `eval_stream.wav`, `logs/` only).
  Board synced by git bundle over scp.
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12.13,
  kernel `6.1.84-13-rk2410-nocsf`, **one boot for all windows**
  (`uptime -s` = 2026-10-30 23:40:24 UTC; uptime 16 h 52 m at the first window
  and 19 h 39 m after the last). Load average 0.00 before the session and
  0.01/0.13/0.16 after. Thermal zones 49.0–53.6 °C before, 54.5–57.3 °C after.
  - Governors: `ondemand` (CPU), `rknpu_ondemand` (NPU), `simple_ondemand`
    (GPU), `vop2_ondemand` (VOP), `dmc_ondemand` (DDR) — untouched;
    frequency snapshots at all 24 marks are provenance, not control. At the
    marks: policy0 2016 MHz, policy4 2208 MHz (the mark ssh itself raises
    them), NPU 950 MHz, GPU 300 MHz, VOP 702 MHz, DMC 1320 MHz.
  - Audio: ES8388 at **card 1** this boot (resolved by name); user audio units
    stopped and held by one keeper ssh session for the whole session; greeter
    Debian-gdm PipeWire pair running. Registered mixer applied; the 10 s guard
    ran 988 checks with **0 reasserts**. ADC non-zero check before the
    session: RMS 5.429 LSB, peak 19, non-zero fraction 0.953.
  - Peripheral set fixed across all windows, as Stage 5/6 and #56: Wi-Fi
    (power save off), optical mouse, Synaptics touchpad, IBM USB keyboard,
    reSpeaker XVF3800 (idle, card 0).
  - CPUs: pipeline and capture pinned to 4–7 (verified per run).
- **Model and runtime:** `artifacts/kws_logits_rk3576.rknn` SHA256
  `d8f1bd2ea97822fd1d607ccbaef220150bc826a740fbc4ca3111189a2b3f2249`;
  librknnrt 2.3.2 at `/usr/lib/librknnrt.so` SHA256
  `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`;
  RKNN-Toolkit-Lite2 2.3.2. Capture binary `artifacts/ea_capture` SHA256
  `4efda832847f4f853d8601a43710ba86a4e39fa6793b0f2ec21ef1edecca4670` from
  edge-audio `23b64fff2dbfac08a77179514b8b5a5d349eb5c4`. Frozen Stage 4
  detector parameters SHA256
  `2c277491d61bd37a505134418e6ff939eb250f87e3c4d7d3af001db6f6deedac`.
  30 warm-up calls per pipeline arm.
- **Instrument:** FNIRSI FNB58, VID:PID 2e3c:5558, serial `0ACE09F574F1`,
  inline at the board DC input, data port on the bench host.
  Operator-recorded chain: **supply → FNB58 → board** (recorded before the
  first window, as registered; unchanged from #56's chain). 100 samples/s
  nominal; measured 1,003,520 samples over 10,034.69 s = 100.005 samples/s;
  four samples per packet share one host `time.time_ns()` timestamp.
- **Bench host:** macOS 26.6.2 (Darwin 25.6.0), `caffeinate -dimsu` held for
  the whole session so logging never paused; logger run under a scratch venv
  (`hidapi==0.15.0`, a bench-only dependency absent from `requirements.txt`).
- **Analysis:** `scripts/fnb58_stage6_energy_analyze.py` (stdlib only,
  registered constants, importing `scripts/fnb58_energy_analyze.py` for #56's
  adopted machinery) and `scripts/kws_stage6_analyze.py` (unchanged), both run
  in the pinned container `rkbase:latest`
  (`sha256:ecd5df33c90a6100f1220d223432ee0c8239dd2f8d2ad71b6230ca11835c4a00`,
  linux/amd64, Ubuntu 22.04): twelve `window` invocations, one
  `kws_stage6_analyze.py` run, then `report`.
- **Evidence (gitignored, on the host):** `results_board_kws_stage6_energy/` —
  `session_capture.jsonl` (the continuous 10,034.7 s capture, 154 MB),
  `marks.jsonl` (pulled from the board), `s6e_p{1,2}_{I0,A0,B200,C200,B1000,C1000}_offsets.json`
  and `_window.json`, `s6e_p0_A0_*` (the smoke), `report.json`,
  `stage6_report.json`, `power_vs_counters.json`, `descriptive_stats.json`,
  `session.log`, `board_state/` and `runs/` (per run `live_run.json`,
  `recompute.json`, `capture_meta.json`, `frames.jsonl`, `windows.jsonl`,
  `events.jsonl`, or I0's residency snapshots and delta). The saved audio
  (`capture.wav`, ~19 MB per run) stays on the board.
