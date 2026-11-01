# Pre-registration: the session drift that sets the boundary-3 resolution floor (issue #67)

Registered on owner adjudication (2026-11-01) and merged before any measured
window. The rules here are fixed; a change would need a new, committed
addendum. A result outside a prediction is a finding, never a cue to adjust
the protocol. A failed window is recorded as failed; the one registered
re-run exception is in "Re-run policy" below.

## Question and scope

#60 (`docs/results-kws-stage6-energy.md`, v0.11.0) established that for
boundary-3 work **the per-window error budget is not the resolution of a
difference between two windows**. Its registered per-window budget was
0.0476–0.0539 % (± 1.4–1.8 mW), summing to 3.2–3.4 mW on a cross-arm
difference, while measured same-arm pass-to-pass agreement was
**1.7–27.3 mW**. `u_repeat` = **27.3 mW, eight times the summed budget**.
Judged on the budget alone all four of #60's batched regimes would have read
"resolved"; three of those apparent savings were drift. #60's registered
floor `max(u_a + u_b, u_repeat)` caught it, but only by *bounding* the drift
— not by explaining it.

That floor now caps every boundary-3 comparison across windows, including
#66, whose effects are 7–38 mW.

**The question (#67), restated as this protocol will answer it:** at the
**block timescale** — same condition, windows minutes rather than hours
apart — what is the repeatability of boundary-3 whole-device power, does a
blocked design resolve a difference smaller than 27.3 mW, and do the
candidate covariates that a prior correlation study could not test
(per-window thermal state, Wi-Fi activity, timed power excursions) vary at
that timescale?

- **Boundary 3 (whole-device at the board DC input), as wired on the bench.**
  Boundaries 1–2 remain NOT measured. The operator re-records the inline
  chain (which meters sit between supply and board, in order) **before the
  first window of this session** — the boundary is "as wired", so it is
  re-recorded, not assumed. Meter self-consumption downstream of the supply
  is part of the boundary as wired.
- Energy is **host-integrated** from meter samples. Power figures are labeled
  "boundary 3, whole-device at the board DC input as wired; host-integrated
  from FNB58 samples".
- **No difference measured here is attributed to any subsystem** — not the
  CPU, not the NPU, not the DDR, not the card. A covariate that varies
  beside power is a covariate, not a cause.
- **This design cannot establish a cause for any candidate it instruments.**
  Causation would require *controlling* the candidate, and governor control
  needs root on the board, which this session does not have (see
  "Device under test"). What this design can do is measure the drift's
  timescale, demonstrate whether blocking buys resolution, and turn three
  untestable candidates into measured ones. That is registered as the limit
  of the claim, in advance.

### Why this design, and why not simply repeat #60

Three facts constrain the design, and the first two were established before
this file:

1. **The limit is temporal separation, not integration.** #60's budget was
   8× below its own repeatability. Longer windows improve only the term that
   is already irrelevant — #66 lists that option explicitly in order to
   reject it, and it is rejected here too.
2. **The drift is not a monotone function of session time.** #60's finding 2
   showed the six pass differences do not follow session time. The
   correlation study below confirms it quantitatively: B200 and C1000 had
   pass-to-pass gaps of 3788 s and 3789 s — the same elapsed time to within
   1 s — and moved **+22.2 mW and −27.3 mW**, opposite signs, 49.5 mW apart
   (n = 2 matched pairs out of 6). So no elapsed-time correction can remove
   the drift, and a design that merely adds passes across a long session
   inherits the same scatter.
3. **Three of #67's six candidates were never recorded per window.** The
   correlation study could not test per-window thermal state, Wi-Fi
   activity, or the timing of the ≥ 4.0 W excursions. The cheapest fix is
   not a new instrument: it is to read them **at the marks**, where an ssh
   round trip is already permitted and already perturbs only the window
   edges.

The design that follows from those three is **short windows, interleaved in
blocks, with the marks instrumented**. Shortening a window trades the budget
term (which has slack) for temporal proximity (which is the actual limit),
and an A/B/B/A block makes a paired difference first-order insensitive to a
linear trend within the block.

### What this design could resolve, and how it gets there

The registered resolution rule is in "Registered rules" below. Its
arithmetic, stated now with #60's measured numbers so the claim is
falsifiable before any window runs:

| Term | At #60's 600 s | At this design's 240 s |
|---|---|---|
| `2·u_offset/T` (u_offset 0.131–0.143 s) | 0.0436–0.0476 % | 0.109–0.119 % |
| plus gap fraction (#60 measured 0.0017–0.0074 %) | 0.0476–0.0539 % | ≈ 0.115–0.125 % |
| absolute, on ~3.3 W | ± 1.4–1.8 mW | ± 3.8–4.1 mW |
| **summed on a difference** | **3.2–3.4 mW** | **≈ 7.6–8.2 mW** |

- #60's six pass differences have **SD = 19.4 mW** (n = 6; mean +3.6 mW,
  range −27.3 to +22.2 mW). If this design's six **block** differences
  scatter just as widely — i.e. if interleaving buys nothing at all — then
  `2·SD/√6` = **15.8 mW**, already below #60's 27.3 mW.
- If interleaving halves the scatter, `2·SD/√6` = 7.9 mW and the **summed
  per-window budget (~8 mW) becomes the binding term**. So **~8 mW is the
  floor of this design**, however well the blocking works. That is stated as
  a limit, not a target.
- The design therefore **fails to beat #60** only if the block differences
  scatter *more widely than across a 2.6 h session*: `SD > 33.4 mW`. That is
  P4's **hard** threshold (the 27.3 mW floor); P4's **pre-committed**
  threshold is the stricter 15.8 mW above.
- **Consequence for #66**, stated now: at 15.8 mW this design resolves the
  1 s arms' 25.7–38.3 mW but **not** the 200 ms arms' 6.8–16.5 mW. #66 needs
  the optimistic case, which is exactly what P3 and P4 test.

## Decision: two arms, six A/B/B/A blocks, 24 windows of 240 s

**Registered: A0 and C1000 only, in six blocks of (A0, C1000, C1000, A0),
24 windows of 240 s, on one boot.** Approximately 2.6 h of session time —
deliberately the same length #60 completed without incident — plus
preparation, the offline recompute and the evidence pull.

Alternatives considered and rejected:

1. **All six of Stage 6's arms again.** Rejected: #67 is a question about
   repeatability at a fixed condition, and six arms spend the block budget
   on conditions instead of on repeats. The arms are chosen instead to make
   the resolution claim demonstrable: **each arm appears twice per block**,
   so each block yields two same-arm within-block differences (the direct
   analogue of #60's `u_repeat`, at the block timescale), and **A0 − C1000** is the
   one difference #60 resolved (+38.3 mW), so P5 can check it reproduces.
2. **Longer windows.** Rejected on #66's own reasoning: it improves a term
   already 8× below the limit.
3. **Controlling the governors.** Rejected as unavailable, not as
   uninteresting — see "Device under test". It is the registered follow-up
   if P6 fails.
4. **Repeating #60's two-pass design with more passes.** Rejected: without
   blocking, each additional pass is separated from the others by hours, so
   it samples the same wide scatter. Blocking is the cheaper route to the
   same resolution per unit of board time, as #66 judged.

**Graceful truncation, registered.** A **block is the atomic unit.** If the
board loses power the session ends at the last **complete** block;
incomplete blocks contribute their windows to the per-window tables and
**nothing** to the block-difference statistics. The board has lost power
unexplained twice (2026-10-29; 2026-10-30), so this is a live case, and
every statistic below is defined for n < 6 blocks.

## Arms (Stage 6's, unchanged in regime, shortened in duration)

| Arm | ALSA period / buffer (samples) | Compute | #60 power |
|---|---|---|---|
| A0 | 320 / 3200 (20 ms) | every frame on arrival | 3.3079 W |
| C1000 | 16000 / 32000 (1 s) | on arrival (50 frames/period) | 3.2696 W |

Each arm is Stage 6's registered entry point `kws_stage6_board.sh arm <arm>
<dir> 360`, unchanged except for the duration: **360 s, not Stage 6's and
#60's 720 s.** The 240 s energy window sits inside the run, 45 s after
launch, leaving a ~75 s tail so a late end mark is still covered.

**Registered consequence of the shorter run, disclosed rather than
discovered:** every residency delta covers 360 s instead of 720 s. Share-
and rate-based quantities (busy share, state shares, entries/s,
interrupts/s, time-in-state shares) are directly comparable to Stage 6's and
#60's; count-based quantities are not, and are reported per second only.
Stage 6's own predictions are **not** re-evaluated as a registered
prediction of this protocol (#60's P7 did that); the counters here exist to
serve the covariates.

**Saved audio is part of the arm, not a confound to remove**, as in Stage 6
and #60: `--save-pcm` is present in both arms and the write *pattern* differs
between them (20 ms chunks in A0, 1 s chunks in C1000).

**Schedule.** Fixed now, not seeded: six literal A/B/B/A blocks, A = A0,
B = C1000.

| Block | Windows, in order |
|---|---|
| 1–6 (each) | A0, C1000, C1000, A0 |

Arm order is therefore **not** randomised, by design: the A/B/B/A sequence is
what makes the paired difference insensitive to a linear trend inside the
block, and randomisation would destroy that. The cost — a fixed
position-within-block effect cannot be separated from the arm — is accepted
and registered: each arm occupies both an early and a late position in every
block, so a linear position effect cancels in the block mean, and a
**non-linear** position effect would not. That residual is declared here, and
it is reported as the within-block same-arm difference (P3), which is
precisely the quantity it would inflate.

## Windows

Per window, driven by `scripts/fnb58_stage6_session.sh` (extended as
registered below), with the FNB58 logger already running — **one continuous
capture for the whole session**, one init and one clean SIGTERM, as #56's
6092 s and #60's 10,034 s captures demonstrated (0 CRC-bad packets, no
wedge, in both):

1. offset probe → `<tag>_offsets.json`
   (`scripts/host_board_clock_offset.py`);
2. the arm launched **detached** on the board;
3. 45 s settle;
4. **instrumented start mark** (see below);
5. **240 s with no ssh to the board at all**;
6. **instrumented end mark**;
7. offset probe into the **same** file (n ≥ 2 required);
8. wait for the arm to exit; 30 s before the next window.

Tags are `drift_b<block>_w<position>_<arm>`, unique and ordered.

### The instrumented mark — new in this registration

This is the one substantive addition to #60's machinery, and it exists
because the prior correlation study found three of #67's candidates had no
per-window record at all. Each mark, in **one** ssh round trip, records in
this order:

1. **the mark's UTC and CLOCK_MONOTONIC timestamps first**, so the window
   boundary is fixed before any of the reads below can perturb anything;
2. `cpufreq` and `devfreq` snapshots (as #60);
3. **every thermal zone's temperature** (`/sys/class/thermal/thermal_zone*/
   temp`) — new; #60 read zones once before and once after the whole
   session, which is why thermal was untestable per window;
4. **network counters** for every interface
   (`/sys/class/net/*/statistics/{rx,tx}_bytes,{rx,tx}_packets`) plus
   `iw dev <if> link` signal where available — new; #60 recorded no network
   counter anywhere, and no interrupt line in its tables carries a network
   or SDIO descriptor, so Wi-Fi left no trace at all;
5. **a full `residency.py` snapshot** — new *as a mark artifact*. #60 took
   one before and one after each 720 s run, so its residency delta spanned
   the whole run and merely *contained* the 600 s power window (83 % of the
   covariate interval overlapped the response interval). Snapshots at the
   marks give a delta over **exactly** the power window.

**The perturbation this adds, registered as a cost.** The mark ssh now does
more work. Because the timestamps are taken first, the extra work falls
*inside* the window at the start mark and *outside* it at the end mark. Its
duration is recorded per mark, and **P2b** below pre-commits a bound on it.
Marks remain the only board ssh between boundaries, as in Stage 5, #56 and
#60.

**One arm at a time, enforced**, by #60's registered mechanism unchanged: a
window aborted after launch tears that arm's process subtree down, and
`arm-start` refuses while a marker file says an arm is in flight. #60's one
declared residual — a reparented I0 `sleep` surviving `arm-stop` — cannot
arise here, because this protocol runs no I0 arm.

**Bracketing is proven, not assumed**, by #60's check unchanged: the arm's
own CLOCK_MONOTONIC span must contain both marks.

## Device under test (fixed for all windows)

Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12, kernel
`6.1.84-13-rk2410-nocsf`, board copy synced clean by git bundle to the commit
that registers this file (or a later commit changing no registered rule),
tracked tree clean and recorded per run. **One boot for all windows**,
recorded with `uptime -s`.

Fixed and identical across all windows, as #60:

- **Audio daemons:** the user PipeWire/WirePlumber units stopped for the
  whole session and held stopped by one keeper ssh session (an idle `sleep`
  — each fresh login would otherwise start and tear down its own
  `systemd --user` manager, Stage 5 finding 3). The greeter's Debian-gdm
  PipeWire pair keeps running; it cannot be stopped without sudo.
- **Mixer:** the registered Stage 4b/5 capture mixer plus loopback off,
  applied by `kws_stage6_board.sh prepare` and guarded every 10 s. The guard
  runs inside every window.
- **ADC non-zero check** before the session (quiet room).
- **CPUs:** pipeline and capture pinned to the A72 cluster (4–7).
- **Governors:** `ondemand` (CPU), and the defaults for NPU, GPU and DDR.
  **None is controlled — no sudo is available on this board** — and all are
  recorded at every mark, now over exactly the power window. This is the
  binding limitation of the whole protocol: the governor candidate can be
  *measured* here and *controlled* only in a root-enabled follow-up, which is
  the registered consequence of a P6 FAIL.
- **Peripherals:** Wi-Fi associated with power save off (the only network
  link), optical mouse, Synaptics touchpad module, IBM USB keyboard,
  reSpeaker XVF3800 (idle). Cards resolved by name
  (`/proc/asound/cards`), since enumeration order changes per boot.
- **Model and runtime:** `artifacts/kws_logits_rk3576.rknn` SHA256
  `d8f1bd2e…f2249`; librknnrt 2.3.2 at `/usr/lib/librknnrt.so` SHA256
  `d31fc19c…738e8`; RKNN-Toolkit-Lite2 2.3.2. Capture `artifacts/ea_capture`
  SHA256 `4efda832…4670`; frozen Stage 4 detector parameters
  `2c277491…eedac`. Re-verified before the session.
- **Bench host:** `caffeinate -dimsu` held for the whole session so logging
  never pauses; the logger runs under a scratch venv with `hidapi==0.15.0`
  (a bench-only dependency, absent from `requirements.txt`).

**Known instrument failure mode.** The meter's USB stack wedges if a session
writes without reading, so **presence is checked with `hid.enumerate()`
only**; recovery is replugging the meter's data cable (the measured power
path is unaffected). A mid-window wedge surfaces as a coverage failure,
which makes the window invalid.

## Registered rules

`scripts/fnb58_stage6_energy_analyze.py` is reused **by import** for
per-window power — the same way #60's analyzer imported #56's — and therefore
so is everything it inherits from #56:
packet power, the 0.5 s gap rule, trapezoidal integration, offset resolution
by median with worst-case uncertainty and spread, mark mapping, the 4.75 V
rail statistic, and the per-window relative budget
`2·u_offset/T + gap fraction + CRC-bad fraction`. **Gaps enter the budget;
they are never filled with data.**

A new analyzer, `scripts/drift_session_analyze.py`, **imports** that
machinery and implements only what is new here: this registration's
per-window validity (the `[230, 270]` s bound in place of #60's hard-coded
`[580, 660]` s, and the tenth check — both below) and the block statistics.
It does not run #60's analyzer unchanged: that script's `WINDOW_BOUNDS_S`
would reject every 240 s window. Its header constants are part of this
registration. **It does not exist yet: it must be written, tested and
committed before the first window**, together with the instrumented-mark
changes, and registering this file is what commits to that. Nothing in it
may change after the first window.

`scripts/drift_correlate.py` (merged under #67, PR #69) is reused unchanged
for the covariate tables, with its three verdicts — `ELIMINATED`,
`SURVIVES`, `UNTESTABLE` — and its rule that one untestable member blocks a
candidate's elimination.

New in this registration:

- **Window length bound `[230, 270]` s** (nominal 240 s mark-to-mark), in
  place of #60's `[580, 660]` s.
- **Validity of a window** — #60's nine checks unchanged (marks present;
  logger stop record present; length in bound; coverage ≥ 99 %; CRC-bad
  ≤ 0.1 % of packets; both offset probes present; each offset uncertainty
  ≤ 0.5 s; offset spread ≤ 0.5 s; the arm's monotonic span containing both
  marks), plus a tenth: **both instrumented marks returned a complete
  snapshot** (thermal zones, network counters and residency all present).
  A window whose snapshot is incomplete is invalid, so a covariate is never
  silently absent for a window that still contributes power.
- **Block validity:** a block is valid when all four of its windows are
  valid. An invalid block contributes no block difference.
- **The block difference:** `d_b = mean(A0 windows of block b) −
  mean(C1000 windows of block b)`, over the block's two windows of each arm.
- **`u_block`**, the within-block repeatability: the largest, over valid
  blocks **and over both arms**, of |the difference between that arm's two
  windows in the block|. This is #60's `u_repeat` statistic — itself a
  maximum over **all** arms — evaluated at the block timescale, and it is
  the quantity that says whether the drift is slow or fast. The two arms'
  pairs are not equivalent: C1000's two windows are adjacent (positions 2
  and 3), while A0's bracket the block (positions 1 and 4), spanning three
  window-slots against C1000's one. A0's pair is therefore the more
  conservative of the two. Both are included; neither may be dropped.
- **The resolution rule for this design.** A difference is **resolved** only
  when it exceeds
  `max(u_a + u_b, 2·SD(d_b)/√n_blocks, u_block)`,
  where `u_a + u_b` is the summed per-window budget of the compared windows.
  The three terms are, in order: integration, the scatter of the paired
  differences, and the drift that survives inside a block. **If `n_blocks`
  < 3 the second term is undefined and the rule falls back to
  `max(u_a + u_b, u_block)`, and the results document must say so** — the
  resolution claim is then weaker.
- **#60's rule is untouched.** `max(u_a + u_b, u_repeat)` remains the
  registered rule for #60's result and for any comparison across a
  #60-shaped session. The rule above governs **this** design only, and it is
  stricter, not looser: it adds a term rather than removing one. Nothing
  here retroactively alters #60's 27.3 mW floor or its verdicts.
- **The standing floor.** Whatever this session measures, the standing floor
  for future boundary-3 comparisons is reported explicitly as a single
  number with the design that earned it, so a later reader cannot quote a
  per-window budget as the resolution of a difference.

## Predictions

Drafted before any measured window of this protocol. Every threshold below
is pre-committed. P3's and P4's are arithmetic on #60's published numbers;
P6–P8 concern quantities **never measured per window before**, so where no
honest prior exists the prediction says so and the quantity is **reported,
not predicted** — which is a weaker claim, declared in advance rather than
discovered afterwards.

- **P1, windows valid:** every attempted window is valid under the ten
  registered checks, and at least three blocks are valid.
- **P2, rail held:** in every window, ≥ 99 % of samples read ≥ 4.75 V.
- **P2b, the instrumented mark is cheap:** every mark's snapshot completes
  in ≤ 1.0 s (≤ 0.42 % of a 240 s window), recorded per mark. A FAIL means
  the added instrumentation perturbs the window edge more than registered,
  and is disclosed as such — the power figures stand, the mark cost does
  not.
- **P3, the drift is slow relative to a block:** `u_block` ≤ **13.6 mW**,
  half #60's cross-session `u_repeat` of 27.3 mW. **PASS** ⇒ temporal
  proximity buys repeatability, and blocking is the right instrument for
  #66. **FAIL** ⇒ the drift has power at the few-minute timescale, no
  interleaving at this block length removes it, and that is the finding —
  it would redirect #66 to a different design entirely rather than being
  read as a protocol fault.
- **P4, the design beats #60's floor:** `2·SD(d_b)/√n_blocks` ≤
  **15.8 mW**, the value #60's own SD of 19.4 mW (n = 6) would give at six
  blocks. Equivalently, `SD(d_b)` ≤ 33.4 mW would already beat 27.3 mW;
  15.8 mW is the pre-committed threshold and 27.3 mW the hard one. A FAIL
  on 15.8 mW with a PASS on 27.3 mW is reported as a partial result, with
  both numbers.
- **P5, #60's one resolved saving reproduces:** `mean(d_b)` ∈
  **[+11.0, +65.6] mW** — #60's A0 − C1000 of +38.3 mW ± its own 27.3 mW
  floor — and resolved above this design's floor. A FAIL is a cross-session
  consistency **finding**, not a method failure; it would mean the one
  result #60 resolved does not reproduce, which is a result about the floor,
  not about batching.
- **P6, governor residency is stable at the block timescale:** within every
  valid block, each arm's two windows' A72 mean frequency differ by ≤ **5 %**
  of their mean, and the DDR sits at a single operating point for ≥ **99.9 %**
  of every window (#60 measured ≥ 99.98 % at 1320 MHz, so this is a real
  threshold, not a formality). **FAIL** ⇒ the governors do move at the block
  timescale, they remain a nominated candidate, and the registered
  consequence is a root-enabled controlled session, pre-registered
  separately. **PASS** ⇒ governor residency is stable while power is not,
  which weakens the candidate without eliminating it.
- **P7, thermal, now per window:** within every valid block, each arm's two
  windows' mean thermal-zone temperature differ by ≤ **1.0 °C**. The
  **correlation** between a window's power and its zone temperature is
  **reported with n, not predicted** — no per-window thermal reading has
  ever been taken on this board, so any threshold would be invented. A
  stability FAIL means thermal state moves inside a block and becomes the
  leading instrumented candidate; either way the correlation is reported
  with its n and with the number of comparisons made.
- **P8, Wi-Fi, now per window:** every window's in-window network traffic is
  ≤ **1.0 MB** in each direction. The link carries only the keeper ssh and
  the marks, so anything above this is uncontrolled traffic. **FAIL** ⇒
  uncontrolled traffic at a scale worth controlling is present, which is
  itself an answer to a candidate #67 could not test at all. As with P7 the
  correlation with power is reported, not predicted.
- **P9, the ≥ 4.0 W excursions, now timed:** excursions are extracted from
  the existing sample stream as events (start, duration, peak), and within
  every valid block each arm's two windows' excursion **duty** differs by
  ≤ **0.5 pp**. #60 measured C1000's ≥ 4.0 W sample fraction at 2.35 % and
  0.99 % in its two passes — a 1.36 pp swing across the session — so
  0.5 pp is a real threshold at the block timescale. **FAIL** ⇒ the
  excursion rate itself is unstable within a block; since the excursion
  fraction is computed from the same samples as the power, this is a
  statement about the shape of the response, **not** an exogenous cause, and
  the results document must say so.

## Interpretation (fixed now)

- **#67 is answered** (`question_answered`) when P1 and P2 PASS and P3, P4,
  P6, P7, P8 and P9 each return a verdict over at least three valid blocks.
  **"Answered" explicitly includes the answer "the drift is irreducible at
  this boundary with this instrument"** — #67's second acceptance criterion
  — which is what a P3 FAIL plus stable covariates in P6–P9 would mean.
- **`floor_lowered`** takes exactly one of four registered values:
  - **`yes`** — P4 PASS. The new standing floor for a blocked boundary-3
    comparison is the measured
    `max(u_a + u_b, 2·SD(d_b)/√n_blocks, u_block)`, reported as a single
    number with this design attached, and #66 becomes answerable for every
    effect above it.
  - **`partial`** — the measured floor beats 27.3 mW but misses the 15.8 mW
    threshold. Both numbers are reported; #66 is answerable only for the
    effects above the measured floor.
  - **`no`** — the measured floor does not beat 27.3 mW. **27.3 mW remains
    the standing floor**, #66 cannot be answered by any design of this
    family, and the result is recorded as #67's "irreducible" outcome for
    *this* design rather than for the instrument in general.
  - **`not_resolved`** — fewer than three valid blocks.
- **A nominated candidate is still not a cause.** A covariate that fails its
  stability prediction (P6, P7, P8, P9) is **nominated**, and the
  registered next step for a nominated candidate is a session that
  *controls* it. No verdict of this protocol licenses the sentence "the
  drift is caused by X", for the reason stated in the scope: nothing here
  manipulates any candidate.
- **The correlation tables are descriptive.** Covariate-versus-power
  statistics are reported with n and with the count of comparisons made, and
  **no p-value is computed** at any n this design reaches.
- **A null does not become a method failure.** The method was adopted in
  #56 and spent in #60. The only outcomes that would impugn it are P1 or P2
  failing.

## Re-run policy (registered now, before any window)

A window that fails **validity** for an instrument, logging or launch reason
(meter wedge, logger crash, coverage or offset failure, an incomplete mark
snapshot, an arm that failed to start or left incomplete evidence) may be
re-run **once**, within the same boot, **immediately, in its own position in
its own block**, after a data-cable replug if the meter wedged, with the
failed attempt disclosed in the results document. A re-run that displaces the
block's A/B/B/A order invalidates the block for the block-difference
statistics, and that is recorded rather than worked around.

**A window may never be re-run because of the value it measured.** Any second
failure of the same window ends that block; the residual is documented and a
follow-up filed.

A board power loss ends the session at the last complete block, as registered
above. Windows from a different boot would not be comparable and are excluded
from every statistic; none will be collected under this pre-registration.

## Disclosures: what was seen before this file

- **All of #60** (`docs/results-kws-stage6-energy.md`): the twelve windows'
  power, the per-window budgets 0.0476–0.0539 %, the six pass differences
  (1.7–27.3 mW) and `u_repeat` = 27.3 mW, the increments table, C1000's
  resolved −38.3 mW, A0 − I0 = +287.8 mW, P6 and P7 FAIL, all ten findings,
  and the per-window counter and distribution tables.
- **All of #56** (`docs/results-fnb58-energy.md`) and **all of Stage 6**
  (`docs/results-kws-stage6.md`) and **Stage 5** via them, as #60's
  pre-registration disclosed.
- **The prior correlation study over #60's existing evidence (#67,
  `scripts/drift_correlate.py`), in full.** This is a *prior look at the
  data this protocol re-measures*, and it is disclosed in detail for that
  reason:
  - The study reproduced #60's six pass differences and `u_repeat` =
    27.292 mW from the per-window mean powers exactly, as a self-check.
  - **50 comparisons** over ~24 per-window covariates against 6 same-arm
    pass differences. **No cause was identified and none could be at n = 12
    windows.**
  - **Eliminated:** elapsed session time as a monotone predictor (the
    matched-gap refutation quoted above), and NPU, GPU and VOP devfreq,
    which sat at a single operating point (950 / 300 / 702 MHz, share 1.0,
    0 transitions) in all 12 windows.
  - **Survived:** CPU time-in-state (A72 mean frequency moved by up to
    162.5 MHz between an arm's passes — I0, 701.4 → 538.9 MHz, whose power
    *rose* 22.2 mW, an opposed sign at n = 1 pair), DDR devfreq (≤ 1.96 MHz
    of mean frequency, 0.15 %), the ≥ 4.0 W excursion fraction (sign
    agreement 5/6, Spearman 0.77 at n = 6 — the largest apparent
    association in the study, and **endogenous**, since it is computed from
    the same samples as the power), and every residency and interrupt
    covariate Stage 6 records.
  - **Untestable from existing evidence:** per-window thermal state,
    Wi-Fi activity, ambient temperature, and the timing of the excursions.
    The one per-window thermal-adjacent signal that did exist — the
    `rockchip_thermal` trip interrupt — fired in exactly 2 of 12 windows
    (A0 pass 2, 11 counts; C200 pass 2, 12 counts), and those two windows'
    power moved in **opposite** directions (−6.8 and +13.2 mW), so it
    discriminated nothing.
  - **A bounds-only decomposition** of each arm's pass delta into its
    ≥ 4.0 W tail and the rest of the distribution: at C1000 the tail term
    moved **−69.0 to −49.9 mW** while the body moved **+22.6 to +41.7 mW**,
    against a total of −27.3 mW. The two ranges are **paired, not
    independent** — they sum to exactly −27.3 mW throughout, so the tail's
    −69.0 goes with the body's +41.7 and the tail's −49.9 with the body's
    +22.6. The tail exceeds `u_repeat` across its whole range; the body does
    only at its upper end, falling below 27.3 mW at its lower end. So the
    claim is that the parts moved in **opposite directions, with the tail
    always larger than `u_repeat`** — not that both did. This is arithmetic
    on the power distribution, attributed to nothing.
  - **An interval mismatch in #60's own covariates:** its residency deltas
    span each arm's whole 720 s run and merely *contain* the 600 s power
    window (83 % overlap). This protocol's instrumented marks fix that, and
    the fix is the direct consequence of the prior look.
- **Two board power losses** (2026-10-29; 2026-10-30 22:28Z → 23:40Z),
  cause unknown.
- **No window of this protocol has run.** A tooling smoke (one ≥ 60 s logged
  interval with instrumented marks, offset probes and one short arm, to
  shake out the new mark path) is allowed before the first window; it is
  **not data**, it will be disclosed in the results document, and any
  tooling change it forces is committed before the first window.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured.** **Boundary 2
  (subsystem energy): NOT measured** (no rail sensing). No difference
  measured here is attributed to the CPU, the NPU, the DDR, the SD card or
  any other subsystem.
- **Causation: NOT established, by construction.** No candidate is
  manipulated in this protocol. Every covariate result is an association at
  a stated n, and the registered next step for a nominated candidate is a
  session that controls it.
- **Governor control: NOT available** (no root on the board). The controlled
  test of the governor candidate is the registered follow-up to a P6 FAIL,
  not part of this session.
- **Per-inference and per-window-of-audio energy: NOT measured.** Any such
  figure would be average power × duration, nothing finer, and none is
  claimed.
- Instrument absolute calibration: NOT characterized (manufacturer spec
  only). Meter self-consumption: NOT characterized — part of the boundary as
  wired.
- **Bench ambient temperature: NOT measured.** The meter's own internal
  temperature (#60 measured 29.6–30.9 °C) is recorded per window as a
  bench-side proxy and labeled as such — it is the instrument's temperature,
  not the room's and not the board's.
- The meter's internal sample clock versus host time: not characterized
  beyond the shared per-packet host timestamps (four samples per packet,
  ~40 ms cadence). No sub-second alignment is claimed, so **no excursion
  event is aligned to a hop, a burst or an ALSA period** — P9's events are
  located in the power stream only.
- **The source of the ≥ 4.0 W excursions: still NOT identified** (open since
  #56). P9 measures their timing and stability; it does not identify their
  trigger, and the excursion fraction remains endogenous to the power.
- Thermal zone calibration and placement: NOT characterized. Zone
  temperatures are the kernel's, read as reported.
- Detection accuracy: not re-measured. With the same arms and bit-identical
  logits, Stage 4's ledger carries over, as in Stage 6 and #60.
- Arms other than A0 and C1000: not measured here. #66's ordering question
  across all six regimes is **not** answered by this protocol; this protocol
  only establishes whether a design exists that could answer it.
- Window lengths other than 240 s, and block lengths other than four
  windows: not measured. The drift's spectrum is sampled at exactly one
  timescale.
