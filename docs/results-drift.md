# The session drift at the block timescale — 2026-11-01 (issue #67)

Pre-registered in `docs/preregistration-drift.md` (#70, `dfa73ae`), registered on
owner adjudication and merged before any measured window. The tooling it
registered was committed before the first window too: the analyzer in #71
(`2c4aeda`) and the session tooling in #72 (`7bd103c`).

The session ran 24 windows of 240 s in six A0 / C1000 / C1000 / A0 blocks, on one
boot of the board (2026-10-30 23:40:24 UTC), from 21:08:09.773Z to 23:44:39.426Z
on 2026-11-01. All 24 sit inside one continuous 9,619 s FNB58 capture logged at
100 samples/s on the bench host. **All 24 windows are valid under the ten
registered checks.**

**Predictions:** P1, P2, P2b, P7 and P8 PASS; P3, P4, P5, P6 and P9 FAIL, each
recorded as a finding. `floor_lowered: no`; `question_answered: true`.

Power figures are **boundary 3, whole-device at the board DC input as wired;
host-integrated from FNB58 samples**. The operator re-recorded the chain for
this session as **supply → FNB58 → board**, with the STEMMA speaker **not
connected**. Boundaries 1 and 2 are NOT measured, and **no difference reported
here is attributed to any subsystem**. Nothing in this protocol manipulates any
candidate, so **no cause is established**.

## Headline

**Blocking does not lower the floor. What it shows instead is that the drift is
concentrated in the continuous arm.**

- **C1000 is stable within a block.** Its within-block pairs agree to 3.5–14.8 mW.
- **A0 is not.** Its within-block pairs disagree by up to **120.6 mW**.
- **Across the whole 2.6 h session,** A0's twelve windows span **196.2 mW**;
  C1000's twelve span **40.9 mW**.

The registered floor is therefore **120.6 mW**, 4.4× #60's 27.3 mW, so **27.3 mW
remains the standing floor**.

| Registered quantity | Threshold | Measured | |
|---|---|---|---|
| `u_block` — max within-block same-arm difference, both arms | ≤ 13.6 mW (P3) | **120.6 mW** (block 5, A0) | FAIL |
| Scatter `2·SD(d_b)/√n_blocks`, n = 6 | ≤ 15.8 mW (P4); hard ≤ 27.3 mW | **46.8 mW** (SD 57.3 mW) | FAIL, both |
| Summed per-window budget `u_A0 + u_C1000` | — | 9.5 mW (4.84 + 4.62) | — |
| **Registered floor** `max(budget, scatter, u_block)` | — | **120.6 mW** | — |
| Mean `d_b` = mean(A0) − mean(C1000) | in [+11.0, +65.6] mW **and** resolved (P5) | **+24.4 mW** — inside the band, **not resolved** | FAIL |

**`floor_lowered: no` does not depend on the both-arms definition of `u_block`.**
The scatter term alone, 46.8 mW, already exceeds 27.3 mW. A C1000-only `u_block`
(14.8 mW) — the defect fixed in #70 before registration — would give the same
verdict.

### The registered consequences, applied — not chosen

- **`floor_lowered: no`.** Per the registration: *"27.3 mW remains the standing
  floor, #66 cannot be answered by any design of this family, and the result is
  recorded as #67's 'irreducible' outcome for this design rather than for the
  instrument in general."*
- **P6 FAIL nominates the governors.** *"A nominated candidate is still not a
  cause … the registered next step for a nominated candidate is a session that
  controls it."* Here that means a **root-enabled session that pins the A72
  governor**, pre-registered separately. No sentence of the form "the drift is
  caused by X" is licensed by this protocol.
- **P9 FAIL is a statement about the shape of the response, not a cause.** The
  registration says so in advance: the excursion fraction is computed from the
  same samples as the power.
- **`question_answered: true`**, because P1 and P2 pass and P3, P4 and P6–P9 each
  returned a verdict over six valid blocks. **That is the protocol's own closing
  rule. It is not issue #67's acceptance.** #67 asks either for a named,
  evidenced source with a demonstrated lower floor, or for the residual shown
  irreducible at this boundary with this instrument. This session establishes
  **neither**: the floor was not lowered, the governor is nominated rather than
  evidenced, and irreducibility is shown for this design only. **#67 stays open.**

## Predictions

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| P1 | Every window valid under the ten checks; ≥ 3 valid blocks | 24/24 valid; 6/6 blocks valid | **PASS** |
| P2 | ≥ 99 % of every window's samples ≥ 4.75 V | 100 % in all 24 | **PASS** |
| P2b | Every mark's snapshot ≤ 1.0 s | max 0.0992 s (48 marks) | **PASS** |
| P3 | `u_block` ≤ 13.6 mW | 120.6 mW | **FAIL** |
| P4 | `2·SD(d_b)/√n` ≤ 15.8 mW (hard: ≤ 27.3 mW) | 46.8 mW | **FAIL**, both |
| P5 | mean `d_b` ∈ [+11.0, +65.6] mW and resolved | +24.4 mW, in band, below the 120.6 mW floor | **FAIL** |
| P6 | Each arm's pair within 5 % on A72 mean frequency; DDR at one point ≥ 99.9 % of every window | 4 A0 pairs fail the A72 clause; 4 C1000 windows fail the DDR clause | **FAIL** |
| P7 | Each arm's pair within 1.0 °C | worst 0.999917 °C — see disclosure 2 | **PASS** (marginal) |
| P8 | ≤ 1.0 MB in-window traffic each direction, every window | max 12,390 B rx / 11,468 B tx | **PASS** |
| P9 | Each arm's pair within 0.5 pp of ≥ 4.0 W duty | 5 C1000 pairs fail | **FAIL** |

## Blocks

Mean power per window, W. The A0 pair is positions 1 and 4, bracketing the block;
the C1000 pair is positions 2 and 3, adjacent.

| Block | w1 A0 | w2 C1000 | w3 C1000 | w4 A0 | A0 pair (mW) | C1000 pair (mW) | `d_b` (mW) |
|---|---|---|---|---|---|---|---|
| 1 | 3.2669 | 3.2724 | 3.2576 | 3.3341 | 67.2 | 14.8 | +35.5 |
| 2 | 3.3002 | 3.2567 | 3.2629 | 3.3433 | 43.1 | 6.2 | +61.9 |
| 3 | 3.3898 | 3.2769 | 3.2832 | 3.3824 | 7.4 | 6.3 | +106.1 |
| 4 | 3.2131 | 3.2503 | 3.2546 | 3.1936 | 19.5 | 4.4 | -49.1 |
| 5 | 3.2082 | 3.2423 | 3.2540 | 3.3288 | 120.6 | 11.7 | +20.4 |
| 6 | 3.2122 | 3.2515 | 3.2550 | 3.2377 | 25.5 | 3.5 | -28.3 |

`d_b` = −49.1 and −28.3 mW in blocks 4 and 6: there, A0 drew **less** than C1000,
reversing the sign of the one saving #60 resolved.

## Windows as executed

Marks are `scripts/drift_mark.py` on the board clock; `scripts/host_board_clock_offset.py`
probed board−host before and after every window (n = 2 each). The board's
`CLOCK_MONOTONIC` rises continuously across all 48 marks, 163,665.3 → 173,055.0 s:
**one boot, no reset, no power loss.**

| Block | Pos | Arm | Start mark (UTC) | Length | u_offset | Spread | Mean power | Budget |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | A0 | 21:08:09.773Z | 240.461 s | 0.1400 s | 0.0026 s | 3.2669 W | ± 4.74 mW |
| 1 | 2 | C1000 | 21:14:47.417Z | 240.428 s | 0.1388 s | 0.0033 s | 3.2724 W | ± 4.29 mW |
| 1 | 3 | C1000 | 21:21:25.071Z | 240.460 s | 0.1409 s | 0.0056 s | 3.2576 W | ± 4.20 mW |
| 1 | 4 | A0 | 21:28:02.772Z | 240.604 s | 0.1381 s | 0.0058 s | 3.3341 W | ± 4.56 mW |
| 2 | 1 | A0 | 21:34:40.534Z | 240.470 s | 0.1413 s | 0.0345 s | 3.3002 W | ± 4.30 mW |
| 2 | 2 | C1000 | 21:41:18.861Z | 240.457 s | 0.1393 s | 0.0076 s | 3.2567 W | ± 4.00 mW |
| 2 | 3 | C1000 | 21:47:56.527Z | 240.600 s | 0.1381 s | 0.0014 s | 3.2629 W | ± 4.40 mW |
| 2 | 4 | A0 | 21:54:34.378Z | 240.489 s | 0.1426 s | 0.0020 s | 3.3433 W | ± 4.77 mW |
| 3 | 1 | A0 | 22:01:12.173Z | 240.488 s | 0.1394 s | 0.0250 s | 3.3898 W | ± 4.64 mW |
| 3 | 2 | C1000 | 22:07:50.001Z | 240.564 s | 0.1448 s | 0.0149 s | 3.2769 W | ± 4.62 mW |
| 3 | 3 | C1000 | 22:14:27.836Z | 240.625 s | 0.1406 s | 0.0079 s | 3.2832 W | ± 4.14 mW |
| 3 | 4 | A0 | 22:21:06.056Z | 240.494 s | 0.1431 s | 0.0212 s | 3.3824 W | ± 4.29 mW |
| 4 | 1 | A0 | 22:27:43.907Z | 240.472 s | 0.1400 s | 0.0013 s | 3.2131 W | ± 4.25 mW |
| 4 | 2 | C1000 | 22:34:21.648Z | 240.512 s | 0.1379 s | 0.0141 s | 3.2503 W | ± 4.12 mW |
| 4 | 3 | C1000 | 22:40:59.427Z | 240.461 s | 0.1351 s | 0.0091 s | 3.2546 W | ± 4.01 mW |
| 4 | 4 | A0 | 22:47:37.150Z | 240.463 s | 0.1409 s | 0.0502 s | 3.1936 W | ± 4.31 mW |
| 5 | 1 | A0 | 22:54:15.083Z | 240.469 s | 0.1440 s | 0.0013 s | 3.2082 W | ± 4.33 mW |
| 5 | 2 | C1000 | 23:00:52.860Z | 240.458 s | 0.1394 s | 0.0050 s | 3.2423 W | ± 4.09 mW |
| 5 | 3 | C1000 | 23:07:30.521Z | 240.565 s | 0.1403 s | 0.0111 s | 3.2540 W | ± 4.51 mW |
| 5 | 4 | A0 | 23:14:08.388Z | 240.466 s | 0.1412 s | 0.0540 s | 3.3288 W | ± 4.81 mW |
| 6 | 1 | A0 | 23:20:46.242Z | 240.449 s | 0.1392 s | 0.0027 s | 3.2122 W | ± 3.98 mW |
| 6 | 2 | C1000 | 23:27:23.667Z | 240.450 s | 0.1410 s | 0.0116 s | 3.2515 W | ± 4.08 mW |
| 6 | 3 | C1000 | 23:34:01.288Z | 240.451 s | 0.1395 s | 0.0008 s | 3.2550 W | ± 4.07 mW |
| 6 | 4 | A0 | 23:40:38.962Z | 240.464 s | 0.1434 s | 0.0021 s | 3.2377 W | ± 4.84 mW |

Every window is 240.43–240.63 s mark-to-mark, inside the registered [230, 270] s.

### Uncertainty budget

The registered per-window budget is `2·u_offset/T + gap fraction + CRC-bad fraction`.

- **Per window:** 0.1229–0.1496 %, i.e. ± 3.98–4.84 mW.
  - `2·u_offset/T`: 0.1123–0.1204 %.
  - Gap fraction: 0.0071–0.0303 %.
  - CRC-bad: 0 throughout.
- **Summed on an arm comparison:** 9.5 mW.

This runs above the pre-registration's estimate of ~0.12 % (≈ 8 mW summed),
which is disclosure 3. **None of it matters to the verdict:** the budget is the
smallest of the three floor terms by a factor of 12.

## Covariates, over exactly the power window

The covariate interval is the power window itself: each window's two
instrumented marks feed `residency.delta()` → `drift_correlate.covariates()`.
#60's covariates came from a whole run that only overlapped its windows by
83 %. Below are the stability verdicts, then the descriptive correlations.

**P6, governors — FAIL, and the two clauses fail in different arms.**

- **The A72 clause fails only in A0 pairs** (4 of 12 pairs):
  - block 1 A0: 1,827 vs 1,965 MHz (7.3 %)
  - block 2 A0: 1,830 vs 2,025 MHz (10.1 %)
  - block 3 A0: 2,044 vs 1,861 MHz (9.4 %)
  - block 5 A0: 2,044 vs 1,888 MHz (7.9 %)
- **The DDR clause fails only in C1000 windows** (4 of 24). DDR left its top
  operating point for 0.28–1.05 s of a window: b1 w2 and b2 w2 at 0.99882,
  b3 w3 at 0.99564, b5 w3 at 0.99603.
- **So the DDR moves are real but land in the arm that did not drift**, and
  cannot account for A0's wander. The A72 governor is the nominated candidate
  that tracks it.

**P7, thermal — PASS, marginal.** See disclosure 2: the worst pair differs by
0.999917 °C against a 1.0 °C threshold, which is the sensor's quantization step,
not a thermal margin.

**P8, Wi-Fi — PASS.** In-window traffic is ~6 KB each direction per window, over
`end0` and `wlan0` (`lo` excluded, as registered). The exception is b3 w3, at
12,390 / 11,468 B — disclosure 1. All of it is about 80× under the 1 MB bound.

**P9, excursions — FAIL**, in five C1000 pairs:
  - block 1 C1000: 1.53 % vs 0.86 % (0.67 pp)
  - block 2 C1000: 1.53 % vs 1.01 % (0.52 pp)
  - block 3 C1000: 1.30 % vs 2.18 % (0.88 pp)
  - block 4 C1000: 0.80 % vs 1.40 % (0.60 pp)
  - block 5 C1000: 0.83 % vs 1.36 % (0.53 pp)

As registered, this describes the **shape** of the response: the ≥ 4.0 W duty is
computed from the same samples as the power.

**Correlations of window power with a covariate** — descriptive. There are three
comparisons, n = 24 each, and no p-value is computed:

| Covariate | Spearman ρ | n |
|---|---|---|
| Window mean thermal state | 0.698 | 24 |
| In-window network bytes | 0.535 | 24 |
| ≥ 4.0 W excursion duty | 0.284 | 24 |

**Don't read the thermal ρ as a lead.** Both power and temperature trend down
across the session — the zones cool from about 56 to 53 °C, and A0 runs higher in
blocks 1–3 — so the correlation is confounded with session time. The network ρ
rests on near-constant byte counts plus one ssh-doubled window.

## The two arms (descriptive)

Not registered quantities: n = 12 windows per arm, nothing manipulated.

| | A0 (no batching, 20 ms) | C1000 (ALSA period 1 s) |
|---|---|---|
| Range over 12 windows | 3.1936 – 3.3898 W (**196.2 mW**) | 3.2423 – 3.2832 W (**40.9 mW**) |
| Mean | 3.2842 W | 3.2598 W |
| Largest within-block pair | 120.6 mW | 14.8 mW |

**A0's windows, ordered by power, against their window covariates:**

| Window | Power | A72 mean | ≥ 4.0 W duty | Thermal |
|---|---|---|---|---|
| b4 w4 | 3.1936 W | 2,044 MHz | 0.100 % | 54.38 °C |
| b5 w1 | 3.2082 W | 2,044 MHz | 0.116 % | 54.61 °C |
| b6 w1 | 3.2122 W | 2,044 MHz | 0.116 % | 54.00 °C |
| b4 w1 | 3.2131 W | 2,044 MHz | 0.083 % | 55.08 °C |
| b6 w4 | 3.2377 W | 2,044 MHz | 0.067 % | 53.62 °C |
| b1 w1 | 3.2669 W | 1,827 MHz | 0.150 % | 55.61 °C |
| b2 w1 | 3.3002 W | 1,830 MHz | 0.233 % | 55.85 °C |
| b5 w4 | 3.3288 W | 1,888 MHz | 0.299 % | 54.46 °C |
| b1 w4 | 3.3341 W | 1,965 MHz | 0.216 % | 55.23 °C |
| b2 w4 | 3.3433 W | 2,025 MHz | 0.250 % | 56.08 °C |
| b3 w4 | 3.3824 W | 1,861 MHz | 0.383 % | 55.38 °C |
| b3 w1 | 3.3898 W | 2,044 MHz | 0.250 % | 56.38 °C |

What the table shows:

- **The five lowest A0 windows (3.19–3.24 W)** all show the A72 cluster at a
  2,044 MHz mean frequency and a duty of 0.067–0.116 %.
- **The seven others (3.27–3.39 W)** show a duty of 0.150–0.383 %, and in six of
  seven a lower A72 mean (1,827–2,025 MHz).

**How far that goes:**

- It is a **split into two groups, not two discrete states** — the upper group
  alone spans 123 mW.
- **The duty separation is endogenous**, as P9 notes, so it restates the power
  difference rather than explaining it.
- **The A72 association is the exogenous one.** It holds in 6 of 7 windows, is
  unmanipulated, and is confounded with session time: the low group sits mostly
  in blocks 4–6.

## Findings

1. **The floor is not lowered: 27.3 mW stands, and #66 cannot be answered by any
   design of this family.** The blocked design's own floor is 120.6 mW, and its
   scatter term alone (46.8 mW) exceeds 27.3 mW. The verdict is therefore robust
   to the definition of `u_block`.

2. **The drift is concentrated in the continuous arm.** At the block timescale,
   C1000 repeats to ≤ 14.8 mW within a block and spans 40.9 mW across the session.
   A0 spans 196.2 mW across the same 2.6 h.
   - **This is not a device-wide baseline shift.** That would move both arms
     together and cancel in `d_b`.
   - **What A/B/B/A cannot separate:** A0's pair brackets the block while
     C1000's is adjacent, so within a block "A0 wanders" and "a wider separation
     wanders" are confounded. The registration declared this in advance.
   - **The session-wide ranges** cover the same span for both arms. They are what
     point at the arm itself.

3. **#60's one resolved saving does not reproduce at this design's floor.**
   Mean `d_b` = +24.4 mW is inside P5's [+11.0, +65.6] mW band, so the *sign and
   size* agree with #60's +38.3 mW. But it is far below the 120.6 mW floor, and
   the block differences range from +106.1 to −49.1 mW.

4. **The A72 governor is the nominated candidate, and only nominated.**
   - P6's A72 clause fails only in A0, the drifting arm.
   - Its DDR clause fails only in C1000, the stable arm.
   - Within A0, the lower-power windows coincide with the A72 cluster held near
     2,044 MHz (association, 6 of 7, confounded with session time).
   - The registered next step is a root-enabled session that **controls** it.

5. **A timescale hypothesis — not tested here.** In #60, A0 was the
   second-most-repeatable of six arms: its two 600 s windows agreed to 6.8 mW.
   Here, in 240 s windows, it is the less repeatable arm.
   - **Consistent with:** A0 varying on a timescale shorter than 600 s, which a
     600 s window averages and a 240 s window resolves.
   - **Why it's untested:** this design samples one timescale, as its coverage
     map registered.
   - **If it holds,** it qualifies #66's reasoning for rejecting longer windows.
     That reasoning was that they improve only the integration term; longer
     windows would also average a few-minute wander in A0.

6. **Integrity is total, so the wander is not a computation difference.** All 24
   runs captured 18,000 frames with zero adapter gap samples, overrun recoveries,
   queue overflows or discontinuities. The offline recompute reproduced all
   **215,424** windows' logits bit for bit, with identical decisions. Every arm
   did bit-identical work; whatever moves A0's power, it is not the computation.

## Deviations and disclosures

1. **An operator ssh ran inside a measured window** — `drift_b3_w3_C1000`, start
   mark 22:14:27Z.
   - **What happened.** A status check by the agent running the session reached
     the board between 22:15:31Z and 22:16:00Z. The registration requires no ssh
     inside a window. The session driver issued none; this was operator error,
     recorded in `deviations.txt` at 22:16:09Z, before any analysis.
   - **Location — exact.** The board's sshd journal, read with `sudo`, records
     the login accepted at **22:15:42.341Z** and its session closed at
     **22:15:42.511Z** — 170 ms. Two independent signals agree with it: the power
     trace's largest single-second peak in that span (5.027 W at 22:15:42Z, host
     time, above every #60 per-window maximum), and the window's network
     counters, at about double the usual in-window traffic (12,390 / 11,468 B).
   - **It is the only one.** The same journal, checked against all 24 windows'
     marks, shows **exactly one** login strictly inside any window — this one.
     The session driver issued none, which is now confirmed by the board's own
     record rather than inferred from the driver's design. (An earlier version
     of this document said the login record was unavailable without root. It
     was readable with `sudo` all along; see disclosure 9.)
   - **Bounded effect.** About 0.2 J over a 240.6 s window, i.e. ~1 mW on that
     window's mean, ~0.5 mW on block 3's `d_b`.
   - **No registered statistic depends on it.** Block 3's C1000 pair is 6.3 mW;
     `u_block` comes from block 5's A0 pair, and the scatter term moves by under
     0.5 mW. The window also shows this session's largest DDR excursion
     (1.05 s), but b5 w3 shows 0.96 s with no ssh, so that is not attributed.
   - **Handling.** The window is retained as registered — not excluded and not
     re-run, since excluding it would be choosing data. Any effect could only
     widen block 3's C1000 pair, i.e. make the floor more conservative.

2. **P7's PASS sits on the sensor's quantization step, not a thermal margin.**
   - **The numbers.** The worst pair (block 3, A0) differs by 0.999917 °C
     against a ≤ 1.0 °C threshold: a margin of 0.000083 °C.
   - **Why.** These thermal zones step in ~0.923 °C increments (e.g. 54,538 →
     55,461 → 56,384 m°C). A window's six-zone, two-reading mean therefore moves
     in ~0.077 °C steps; 0.999917 °C is exactly 13 of them, and the threshold
     falls between 13 and 14.
   - **What stands, and what doesn't.** The PASS stands — the registered rule is
     ≤ 1.0 °C. It **cannot** be read as evidence that thermal state is stable
     within a block: the threshold is comparable to the sensor's resolution.

3. **The per-window budget ran above the pre-registration's estimate:**
   0.1229–0.1496 % (± 3.98–4.84 mW) against ~0.115–0.125 %.
   - **Cause.** The gap term. Its 24–73 ms per window is mostly the uncovered
     edges between the marks and the nearest ~40 ms packets — a fixed absolute
     time. That is ~2.5× larger as a fraction of 240 s than of 600 s, and the
     estimate carried #60's 600 s gap fraction over unchanged.
   - **Effect.** It is a measured quantity, not a threshold. The summed budget is
     9.5 mW against the estimated ~8 mW, and it is the smallest floor term.

4. **`iw` is not installed.** It was not installed for this session: doing so
   would have added a package to the device under test mid-protocol. The
   registered "`iw dev <if> link` signal where available" was read from
   `/proc/net/wireless` instead — the same link quality and signal level. It is
   descriptive only; P8 uses the byte counters. (An earlier version said `iw`
   could not be installed without root. That reason was wrong; see
   disclosure 9.)

5. **A registered tooling smoke ran before the session** — not data, disclosed in
   full in #72. It was one 240 s window, passed all ten checks, and forced no
   tooling change.
   - **What it showed.** It read 90 mW below #60's A0 on the same boot. At the
     time the cause was not identified.
   - **What this session adds.** It lies inside A0's own 196 mW range here. It is
     the same phenomenon, not an anomaly.

6. **The mixer guard's log is shared** by #60, the smoke and this session. **For
   this session alone:** 951 checks, **0 reasserts**.

7. **No window failed validity, and nothing was re-run.** No board power loss —
   one boot throughout. No meter wedge: presence was checked with
   `hid.enumerate()` only.

8. **The ES8388 enumerated as card 1** this boot; every script resolves it by
   name.

9. **The registration's statement that "no sudo is available on this board" was
   wrong, and this document repeated it.** The board has had passwordless
   `sudo` since #41 (`radxa` is in the `sudo` group), and #41 used it to pin the
   DDR clock and set the A72 governor to `performance`, with every change saved
   and restored. The false premise sits in two places in
   `docs/preregistration-drift.md` (the governors line under "Device under test"
   and the coverage line "Governor control: NOT available"). That file is
   registered and is not edited; it is corrected here instead.
   - **It changes no verdict.** The statement is a premise about the device, not
     a registered rule. The protocol registered an observational design and
     evaluated no manipulation either way, so every prediction, the floor and
     `floor_lowered: no` stand exactly as computed.
   - **What it did change: three statements here, now corrected.** Coverage said
     governor control was "NOT available"; disclosure 4 gave a false reason for
     not using `iw`; and deviation 1 said the login record needed root, which
     led to the location being estimated rather than read. The record is now
     read, in deviation 1.
   - **What it means for the next step.** The registered "root-enabled session
     that controls the A72 governor" needs no new access. It runs on this board
     as configured.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured. Boundary 2 (subsystem
  energy): NOT measured.** No difference is attributed to the CPU, the NPU, the
  DDR, the card or anything else.
- **Causation: NOT established, by construction.** No candidate was manipulated.
  The governor is nominated; controlling it is the registered next step.
- **Governor control: NOT exercised** — this protocol registered an
  observational design and manipulated nothing. It was **available**: the board
  has passwordless `sudo` (disclosure 9), which #41 used to pin the DDR clock
  and set the A72 governor.
- **Per-inference energy: NOT measured.** Every figure is average power ×
  duration.
- **Instrument calibration** is NOT characterized (manufacturer spec only).
  Meter self-consumption is NOT characterized — it is part of the boundary as
  wired.
- **Ambient temperature: NOT measured.** **Thermal resolution:** zones step
  ~0.923 °C (disclosure 2).
- **Sub-second alignment: not claimed.** No excursion event is aligned to a hop,
  a burst or an ALSA period.
- **The source of the ≥ 4.0 W excursions: still NOT identified** (open since
  #56). P9 measured their stability, not their trigger.
- **The drift's timescale** is sampled at one window length (240 s) and one block
  length. The 600 s comparison in finding 5 is a hypothesis.
- **Arms other than A0 and C1000: not measured** here. #66's ordering question is
  not answered, and per `floor_lowered: no` cannot be by a design of this family.
- **Detection accuracy: not re-measured.** With bit-identical logits, Stage 4's
  ledger carries over.

## Provenance

- **Code:** run commit `7bd103c` on host and board, both tracked trees clean.
  - Pre-registration: `dfa73ae` (#70).
  - Analyzer: `2c4aeda` (#71).
  - Session tooling: `7bd103c` (#72).
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12.13, kernel
  `6.1.84-13-rk2410-nocsf`.
  - **One boot** (`uptime -s` 2026-10-30 23:40:24 UTC), the same boot as #60.
    Load 0.00 before and 0.07 / 0.14 / 0.16 after. Thermal zones 51–55 °C
    before, 49–54 °C after.
  - **Governors:** `ondemand` on both CPU policies at all 48 marks, uncontrolled.
    NPU 950 MHz, GPU 300 MHz, VOP 702 MHz and DMC 1320 MHz at every mark.
  - **Audio:** ES8388 on card 1. User audio units stopped and held by one keeper
    ssh; the greeter's Debian-gdm pair still running. Mixer applied and guarded.
    ADC check at 21:07:14Z: RMS 5.625 LSB, peak 15, non-zero fraction 0.954.
  - **Peripherals,** identical to #60: Wi-Fi AIC8800D80, optical mouse, Synaptics
    touchpad, IBM keyboard and UltraNav hub, reSpeaker XVF3800, USB hub.
    STEMMA speaker **not connected**. CPUs: pipeline and capture pinned to 4–7.
- **Model and runtime:** `artifacts/kws_logits_rk3576.rknn` SHA256
  `d8f1bd2e…f2249`; librknnrt 2.3.2 SHA256 `d31fc19c…738e8`; capture
  `artifacts/ea_capture` SHA256 `4efda832…4670`; frozen Stage 4 detector
  parameters SHA256 `2c277491…eedac`.
- **Instrument:** FNIRSI FNB58, VID:PID 2e3c:5558, serial `0ACE09F574F1`, inline
  at the board DC input.
  - Chain re-recorded by the operator before the first window as
    **supply → FNB58 → board**.
  - 961,976 samples over 9,619.28 s = 100.005 samples/s.
  - 240,494 packets, **0 CRC-bad**.
- **Bench host:** macOS, with `caffeinate -dimsu` held for the whole session. The
  logger ran under a scratch venv with `hidapi==0.15.0`.
- **Analysis:** `scripts/drift_session_analyze.py`, with registered constants, in
  the pinned container `rkbase:latest`
  (`sha256:ecd5df33c90a6100f1220d223432ee0c8239dd2f8d2ad71b6230ca11835c4a00`):
  24 `window` invocations, then `report`.
- **Evidence** (gitignored, on the host), `results_board_kws_drift/`:
  - the capture, `session_capture.jsonl`;
  - the 48 instrumented marks, `marks.jsonl`;
  - per-window offsets and analyzer output;
  - `report.json` and `session.log`;
  - `operator_record.txt` and `deviations.txt`;
  - `runs/` — per run `live_run.json`, `recompute.json`, `capture_meta.json`,
    `windows.jsonl` and `events.jsonl`.

  The saved audio (`capture.wav`) stays on the board.
