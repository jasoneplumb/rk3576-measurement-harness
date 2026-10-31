# Pre-registration: duty-cycled whole-device energy — Stage 6's regimes via FNB58 (issue #60)

Committed and pushed before any measured window. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed window is recorded as failed; the one registered re-run exception is
in "Re-run policy" below. Nothing in this file may be edited after the first
measured window; a change would need a new, committed addendum.

## Question and scope

Stage 6 (#40, `docs/results-kws-stage6.md`) measured duty cycling of the
keyword-spotting pipeline as **power-state residency and latency only, with
energy explicitly NOT measured at any boundary** — a deliberate choice,
because boundary-3 energy then meant an operator reading a DROK by eye at
every window boundary (±10 s read slop, ~1.6–2 % budget per window) against
a whole-pipeline increment of 0.30 W.

#56 (`docs/results-fnb58-energy.md`, v0.10.0) removed that constraint and set
`method_adopted: true`: automated FNIRSI FNB58 logging at 100 samples/s, with
no operator in the loop and no board ssh between a window's marks, at
0.0150–0.0177 % per window. #56's own coverage section names the gap this
experiment closes: *"Duty-cycled conditions (Stage 6 regimes): not
re-measured here."*

**The question (#60), restated as this protocol will answer it:** for Stage 6's
six regimes, does batching the pipeline's work change **whole-device average
power at boundary 3**, and if so, by how much and in what order?

- **Boundary 3 (whole-device at the board DC input), as wired on the bench.**
  Boundaries 1–2 remain NOT measured. The operator re-records the inline
  chain (which meters sit between supply and board, in order) **before the
  first window of this session** — the chain was "supply → FNB58 → board" on
  2026-10-30, but the board has lost power since and the boundary is "as
  wired", so it is re-recorded, not assumed. Meter self-consumption
  downstream of the supply is part of the boundary as wired.
- Energy is **host-integrated** from meter samples (the FNB58 exposes no
  energy register). Power figures are labeled "boundary 3, whole-device at
  the board DC input as wired; host-integrated from FNB58 samples".
- **Energy per window is average power × window length.** There is no
  per-inference energy here, and none will be claimed.
- Meter absolute calibration is NOT characterized; manufacturer spec only.
  Within-session increments are unaffected to first order.

### The design tension, resolved here rather than later

Stage 6's own data predict a null, and this pre-registration says so plainly
rather than hoping for an effect. Across every pipeline arm the A72 busy
share stayed within 0.0432–0.0466 and the `cpu-sleep` share within
0.9487–0.9542, so **the cores do the same work and idle in the same state**;
the RK3576 exposes only WFI and `cpu-sleep` (370 µs exit latency, 900 µs
target residency) and **no cluster idle state**, so batching has no deeper
idle to reach. What batching did change is how *often* things wake: A72 idle
entries 461 → 176/s, total interrupts 893 → 535/s, evaluator wakeups
76.4 → 27.4/s, NPU runtime-PM active share 0.993 → 0.915, and A72 residency
at its lowest frequency (408 MHz) 6–9 % → 26–27 %. Those are the only
mechanisms available, and their plausible energy scale is single-digit
milliwatts.

A null is therefore the expected outcome — and it is **strong rather than
vacuous only because the instrument is now good enough for the bound to
mean something**. At the registered 600 s window with the offset
uncertainties #56 measured (u_offset ≈ 0.14 s), the budget is
`2·u_offset/T` ≈ 0.047 %, plus a gap fraction of order 0.002 % and no CRC
term: about **0.05 %, or ~1.5 mW on a ~3.0 W device**. Stage 6 could not
have said anything about energy; this protocol can say "no difference larger
than X", and X is small enough to be informative.

**But 1.5 mW is not the honest floor, and this registration refuses to
pretend otherwise.** The integration budget bounds how well one window
measures *itself*. What bounds a comparison between two arms measured ~20
minutes apart is session drift — thermal state, Wi-Fi activity, whatever
produced #56's ~1 A spikes. So the limiting term is registered as
**same-arm pass-to-pass agreement**:

> `u_repeat` = the largest `|pass 1 − pass 2|` over the six arms. Any
> cross-arm difference counts as **resolved** only if it exceeds
> `max(u_a + u_b, u_repeat)`.

The rule is fixed now; the number comes from the measured passes. This is
why the session runs two passes: without them the resolution claim would
rest on a budget that ignores drift. The headline either way is a bound —
**"no batched arm differs from A0 by more than X W"** — reported as a
result, not a failure.

## Decision: all six arms, two passes

**Registered: all six of Stage 6's arms, two passes, twelve 600 s windows,
in Stage 6's own seeded order, on one boot.** Approximately 2.6 h of
unattended session time, plus preparation, the offline recompute and the
evidence pull.

The alternative considered was a reduced set bracketing the question
(I0, A0, B1000, C1000 × 2 passes, ~1.7 h of windows), which the board's
reliability argues for: it has lost power unexplained **twice in three
days** (2026-10-29, and again 2026-10-30 22:28Z → 23:40Z, ≤ 72 min
unpowered), so losing the tail of a long session is a real risk. The full
set is registered anyway, for four reasons:

1. **Stage 6 has counters for all six arms.** A power result for four of
   them makes the power-versus-counters comparison partial exactly where
   #60 asks for it.
2. **#60's second question needs the 200 ms arms.** "How does the saving
   scale with the hop interval, and where does it stop paying?" cannot be
   answered from the endpoints alone. If an effect does appear, a reduced
   set would force a second session — and a second boot, which is the one
   thing cross-arm comparison cannot absorb.
3. **Truncation degrades gracefully.** Pass 1 contains all six arms, so a
   power loss in pass 2 still leaves every arm measured once; only
   `u_repeat` and the second pass are lost, and the loss is disclosed.
4. **The marginal cost is ~45 min of unattended time**, against the cost of
   a whole second session.

Registered consequence of the risk: **if the board loses power, the session
ends at the last completed window.** The remaining arms are not run in a new
boot under this pre-registration; the residual is documented and a follow-up
filed.

## Arms (Stage 6's, unchanged)

| Arm | ALSA period / buffer (samples) | Compute | Stage 6 median L_sd |
|---|---|---|---|
| I0 | no capture, no pipeline | none | — (idle reference) |
| A0 | 320 / 3200 (20 ms) | every frame on arrival | 4.0 ms |
| B200 | 320 / 3200 | compute burst every 200 ms | 125.7 / 126.7 ms |
| C200 | 3200 / 6400 (200 ms) | on arrival (5 frames/period) | 94.6 / 94.5 ms |
| B1000 | 320 / 3200 | compute burst every 1000 ms | 598.3 / 593.4 ms |
| C1000 | 16000 / 32000 (1 s) | on arrival (50 frames/period) | 578.5 / 578.9 ms |

Each arm is `scripts/kws_stage6_board.sh arm <arm> <dir> 720`, the registered
Stage 6 arm entry point unchanged, so every pipeline arm runs
`live_eval.py --cpus 4-7 --mode run --backend rknn --model
artifacts/kws_logits_rk3576.rknn --source alsa --save-pcm` with that arm's
period/buffer/burst flags, 30 warm-up calls, and a 1 MiB pipe in burst mode;
I0 brackets a sleep with two residency snapshots. **720 s, not Stage 6's
600 s:** the 600 s energy window sits inside the arm's run, 45 s after
launch, leaving a ~75 s tail so a late end mark is still covered.

Because the arms are Stage 6's own, each window records **its own residency
delta over the same interval as its power** — the counters and the watts come
from one interval rather than from two sessions compared by assumption. That
is what lets the null be attached to a reproduced regime (P7) instead of an
assumed one.

**Saved audio is part of the arm, not a confound to remove.** `--save-pcm`
writes ~19 MB per pipeline run, and batching changes the *pattern* of those
writes (20 ms chunks in A0 and the B arms, 1 s chunks in C1000) as much as it
changes wakeups. It is present in every pipeline arm and absent in I0, as in
Stage 6, and it is a candidate mechanism for any difference that does appear.

**Schedule.** Stage 6's registered order, from
`random.Random(6 * 10 + pass)` (`kws_stage6_board.sh schedule`), reused
unchanged so arm order is decorrelated from drift *and* identical to the
session the counters come from:

- **Pass 1:** I0, B200, C1000, C200, A0, B1000
- **Pass 2:** B200, C1000, B1000, I0, A0, C200

## Windows

Per window, driven by `scripts/fnb58_stage6_session.sh` (registered here),
with the FNB58 logger already running — **one continuous capture for the
whole session**, one init and one clean SIGTERM, as #56's 6092 s capture
(0 CRC-bad packets, no wedge) demonstrated:

1. offset probe → `<tag>_offsets.json`
   (`scripts/host_board_clock_offset.py`);
2. the arm launched **detached** on the board
   (`kws_stage6_energy_board.sh arm-start <pass> <arm>`);
3. 45 s settle;
4. `kws_stage5_board.sh mark <tag>_start`;
5. **600 s with no ssh to the board at all**;
6. `kws_stage5_board.sh mark <tag>_end`;
7. offset probe into the **same** file (n ≥ 2 required);
8. wait for the arm to exit; 30 s before the next window.

Tags are `s6e_p<pass>_<arm>`. The whole sequence is scripted, not hand-issued:
in #56 a hand-issued end mark landed 201 s late and stretched a window to
2001 s. Marks are the only board ssh between boundaries, and their
perturbation is at the window edges, as in Stage 5 and #56. Marks append to
`results_board_kws_stage5/marks.jsonl`, which therefore carries Stage 5's,
#56's and this session's marks; the labels are unique.

**One arm at a time, enforced.** `kws_stage6_board.sh arm` has no
no-pipeline guard of its own, so an arm left running by an aborted window
would contaminate the next window's condition without failing any validity
check. Two things prevent it: a window aborted after its arm was launched
always tears that arm's whole process subtree down (`arm-stop`), and
`arm-start` **refuses** while an arm is in flight. In-flight is tracked by a
marker file written at launch and cleared only by the arm's own exit or by
`arm-stop` — not by a process pattern, because I0 spawns neither
`live_eval.py` nor `ea_capture` (it is a shell running `residency.py` twice
around a sleep) and an orphaned sleep cannot be pattern-matched safely: the
keeper ssh session holds an idle sleep too. A crashed launcher therefore
leaves the marker in place and the next `arm-start` refuses. A stray arm
produces a loud refusal and a skipped window, never a silent overlap.

The one residual case, stated rather than left implicit: if a launcher is
killed outright, `arm-stop` pattern-kills any reparented `live_eval.py` or
`ea_capture` — the processes that actually consume power and write
evidence — but a reparented I0 `sleep` would survive it. That orphan is a
blocked process which performs no work and writes nothing (the shell that
would have written `residency_post.json` is the one that died), so its
contribution to a window is nil; it is disclosed here as a known limit of
the guard, not as a measured condition.

**Bracketing is proven, not assumed.** Marks record `monotonic_s` and each
arm records its own CLOCK_MONOTONIC span (`live_run.json`'s
`monotonic_span_ns`, or I0's two residency snapshots) — the same board clock,
so the analyzer checks containment directly, with no host mapping and no
mid-window liveness ssh.

## Device under test (fixed for all windows)

Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12, kernel
`6.1.84-13-rk2410-nocsf`, board copy `~/rk3576-harness` synced clean by git
bundle to the commit that adds this file (or a later commit changing no
registered rule), tracked tree clean and recorded per run. **One boot for all
windows**, recorded with `uptime -s` (kernel boot; `journalctl --list-boots`
reports a later instant and is not used for this).

Fixed and identical across all windows, as Stage 6:

- **Audio daemons:** the user PipeWire/WirePlumber units stopped for the whole
  session and held stopped by one keeper ssh session (an idle `sleep` — each
  fresh login would otherwise start and tear down its own `systemd --user`
  manager, Stage 5 finding 3). The greeter's Debian-gdm PipeWire pair keeps
  running; it cannot be stopped without sudo.
- **Mixer:** the registered Stage 4b/5 capture mixer plus loopback off,
  applied by `kws_stage6_board.sh prepare` and guarded every 10 s. The guard
  runs inside every window, I0 included.
- **ADC non-zero check** before the session (quiet room).
- **CPUs:** pipeline and capture pinned to the A72 cluster (4–7).
- **Governors:** `ondemand` (CPU), and the defaults for NPU, GPU and DDR.
  **None is controlled** (no sudo); all are recorded at every mark.
- **Peripherals:** Wi-Fi associated with power save off, optical mouse,
  Synaptics touchpad module, IBM USB keyboard, reSpeaker XVF3800 (idle).
  Cards resolved by name (`/proc/asound/cards`), since enumeration order
  changes per boot.
- **Model and runtime:** `artifacts/kws_logits_rk3576.rknn` SHA256
  `d8f1bd2e…f2249`; librknnrt 2.3.2 at `/usr/lib/librknnrt.so` SHA256
  `d31fc19c…738e8`; RKNN-Toolkit-Lite2 2.3.2. Capture `artifacts/ea_capture`
  SHA256 `4efda832…4670`; frozen Stage 4 detector parameters
  `2c277491…eedac`.
- **Bench host:** `caffeinate -dimsu` held for the whole session so logging
  never pauses; the logger runs under a scratch venv with `hidapi==0.15.0`
  (a bench-only dependency, absent from `requirements.txt`).

**Known instrument failure mode.** The meter's USB stack wedges if a session
writes without reading, so **presence is checked with `hid.enumerate()`
only**; recovery is replugging the meter's data cable (the measured power
path is unaffected). A mid-window wedge surfaces as a coverage failure, which
makes the window invalid.

## Registered rules

`scripts/fnb58_stage6_energy_analyze.py` implements them; its header
constants are part of this registration. It **imports
`scripts/fnb58_energy_analyze.py`** so that #56's adopted machinery is reused
rather than restated: packet power (mean v×a of a packet's CRC-valid samples
at its shared host timestamp, CRC-bad packets excluded and counted),
trapezoidal integration over consecutive packets spaced ≤ 0.5 s, larger
spacings and uncovered edges as gap time, mean power = energy / covered time,
window energy = mean power × window length, the 4.75 V rail statistic, offset
resolution by median with worst-case uncertainty and spread, and the
per-window relative budget `2·u_offset/T + gap fraction + CRC-bad fraction`.
**Gaps enter the budget; they are never filled with data.**

New in this registration:

- **Window length bound `[580, 660]` s** (nominal 600 s mark-to-mark), in
  place of #56's `[1750, 2100]` s.
- **Bracketing check:** the arm's own monotonic span must contain both marks.
- **Per-arm aggregation:** an arm's power is the mean of its valid windows'
  mean powers; its uncertainty is the **worst** of their absolute budgets.
- **The repeatability floor:** `u_repeat` = the largest same-arm
  `|pass 1 − pass 2|`; a difference is resolved only above
  `max(u_a + u_b, u_repeat)`. If no arm has two valid windows, `u_repeat` is
  undefined, the floor falls back to the summed budgets alone, **and the
  results document must say so** — the resolution claim is then weaker.
- **Validity of a window** (all nine must hold): marks present; logger stop
  record present; length in `[580, 660]` s; coverage ≥ 99 %; CRC-bad
  ≤ 0.1 % of packets; both offset probes present (a lone probe has spread 0
  and does not count as bracketing); each offset uncertainty ≤ 0.5 s; offset
  spread ≤ 0.5 s; the arm's monotonic span containing both marks. An invalid
  window is reported as such; the predictions are still evaluated over what
  remains.

## Predictions

Drafted before any measured window of this protocol. P3 and P4 are informed
by #56's measured figures and P5–P7 by Stage 6's counters — all disclosed
below; none of them is a window of this protocol, which no run has yet
produced.

- **P1, windows valid:** every attempted window is valid under the nine
  registered checks, and every arm has at least one valid window.
- **P2, rail held:** in every window, ≥ 99 % of samples read ≥ 4.75 V.
- **P3, idle reference consistent with #56:**
  `|power(I0) − 2.9712 W| ≤ 0.15 W`. I0 is #56's E3 configuration (no
  pipeline, user audio units stopped, keeper ssh held) plus Stage 6's 10 s
  mixer guard, on a different boot. A FAIL is a cross-session consistency
  finding, not a method failure.
- **P4, the pipeline increment reproduces:**
  `power(A0) − power(I0)` lies in `[0.20, 0.42] W` and is resolved above its
  floor. A0 is the continuous-listening pipeline #56 measured as
  E2 − E3 = +0.3140 ± 0.0011 W; the band allows for the mixer guard, the
  different boot and the uncontrolled governor.
- **P5, the central null, bounded:** for every batched arm
  X ∈ {B200, C200, B1000, C1000}, `|power(X) − power(A0)| ≤ 0.10 W` — i.e.
  batching does not move whole-device average power by more than 0.10 W,
  which is ≈ 3 % of whole-device power and ≈ 32 % of the pipeline's own
  increment. A FAIL is a **positive finding about duty cycling**, not a
  protocol problem.
- **P6, savings ordered — conditional, and vacuous by default:** *if* any
  batched arm's difference from A0 exceeds its floor, then more batching
  never costs more power and ALSA-period batching saves at least as much as
  compute-burst batching at the same interval:
  `C1000 ≤ C200 ≤ A0`, `B1000 ≤ B200 ≤ A0`, `C200 ≤ B200`, `C1000 ≤ B1000`
  (all on mean power). If **no** batched arm resolves against A0, P6 is
  recorded as **VACUOUS** — explicitly not a PASS, so a null collects no
  free credit.
- **P7, the regimes reproduce:** `scripts/kws_stage6_analyze.py`, run
  unchanged over this session's twelve runs, returns PASS for all eight of
  Stage 6's predictions P1–P8. Its W1/W2 verdicts are **vacuous here** — this
  session runs no sub-experiment W — and are disregarded, as registered now.
  A P7 FAIL does not invalidate any power figure; it narrows the claim from
  "Stage 6's regimes, reproduced" to "the regimes as measured in this
  session", and is disclosed either way. Stage 6's P8 cleared its threshold
  by 0.002 in pass 2, so a marginal FAIL there is a live possibility.

## Interpretation (fixed now)

- **#60 is answered** (`question_answered`) when P1 and P2 PASS and every
  batched arm has a power difference against A0 that the analyzer can
  evaluate. That is the question "does batching change whole-device power"
  having an answer — **including the answer "no"**.
- **`batching_saves_power`** takes exactly one of four registered values:
  - **`no`** — no batched arm resolves against A0. The result is the bound
    `no_difference_larger_than_w`: duty cycling buys latency headroom and
    wakeup-count reduction, but **not measurable whole-device energy** on
    this SoC, down to that bound. This is the expected outcome and a
    complete answer to #60's question 1.
  - **`yes`** — every resolved batched arm sits *below* A0. Then #60's
    question 2 is answered by the per-arm increments and P6's ordering.
  - **`costs`** — some resolved batched arm sits *above* A0: batching costs
    power. A finding, reported as such.
  - **`not_resolved`** — evidence missing (an arm with no valid window).
- **The headline figure is the bound**, `no_difference_larger_than_w` =
  the largest, over the batched arms, of `max(|Δ vs A0|, floor)`. It is
  reported with `u_repeat` beside it, so a reader can see whether the limit
  is the instrument or the session.
- **#60's question 3** (does the NPU's occasional runtime-suspend show up as
  power, or only as the ~3 ms latency Stage 6 measured?) is answered by the
  1 s arms, where the NPU active share falls to 0.915–0.942: if their power
  does not resolve against A0, the suspend's energy effect is bounded below
  the floor and remains **a latency cost only**. No attempt is made to
  attribute any difference *to* the NPU — boundary 2 is not measured.
- **A null does not become a method failure.** The method was adopted in
  #56; this experiment spends it. The only outcomes that would impugn the
  method are P1 or P2 failing.

## Re-run policy (registered now, before any window)

A window that fails **validity** for an instrument, logging or launch reason
(meter wedge, logger crash, coverage or offset failure, an arm that failed to
start or left incomplete evidence) may be re-run **once**, within the same
boot, after a data-cable replug if the meter wedged, with the failed attempt
disclosed in the results document. **A window may never be re-run because of
the value it measured.** Any second failure of the same window ends that
arm's contribution; the residual is documented and a follow-up filed.

A board power loss ends the session, as registered above. Windows from a
different boot would not be comparable and are excluded from `u_repeat`; none
will be collected under this pre-registration.

## Disclosures: what was seen before this file

- **All of Stage 6** (`docs/results-kws-stage6.md`): the full residency,
  latency and interrupt tables quoted above, P1–P8 PASS in both passes,
  W1 FAIL / W2 PASS, and the headline that batching changes wakeup counts but
  not busy or idle-depth shares.
- **All of #56** (`docs/results-fnb58-energy.md`): E1 3.0031 ± 0.0005 W,
  E2 3.2852 ± 0.0006 W, E3 2.9712 ± 0.0005 W, E2 − E3 = +0.3140 ± 0.0011 W,
  E3 − E1 = −0.0319 ± 0.0010 W; per-window budgets 0.0150–0.0177 %;
  u_offset 0.1363–0.1417 s; 0 CRC-bad packets in 152 309 over 6092 s;
  the within-window distributions (E2 bursty: 15.40 % of samples ≥ 3.5 W);
  the ~1 A / 4.2–4.4 W spikes at idle too, source NOT identified; and the
  wiring deviation (the DROK is out of the chain).
- **All of Stage 5** (`docs/results-kws-stage5.md`) via #56.
- **Two board power losses** (2026-10-29; 2026-10-30 22:28Z → 23:40Z), cause
  unknown. The board was verified up at 2026-10-31T04:12Z on the boot of
  2026-10-30 23:40:24, tracked tree clean.
- **The meter enumerated** (`hid.enumerate()` only, no write) before this
  file was written: VID:PID 2e3c:5558, serial `0ACE09F574F1`, product
  "FNB-58" — not wedged.
- **No window of this protocol has run.** A tooling smoke (one ≥ 60 s logged
  interval with marks, offset probes and one short arm, to shake out the
  end-to-end path) is allowed before the first window; it is **not data**,
  it will be disclosed in the results document, and any tooling change it
  forces is committed before the first window.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured.** **Boundary 2
  (subsystem energy): NOT measured** (no rail sensing). No difference
  measured here is attributed to the CPU, the NPU, the DDR, the SD card or
  any other subsystem.
- **Per-inference and per-window-of-audio energy: NOT measured.** Any such
  figure would be average power × duration, nothing finer, and none is
  claimed in this experiment.
- Instrument absolute calibration: NOT characterized (manufacturer spec
  only). Meter self-consumption: NOT characterized — part of the boundary as
  wired.
- The meter's internal sample clock versus host time: not characterized
  beyond the shared per-packet host timestamps (four samples per packet,
  ~40 ms cadence). No sub-second alignment is claimed, so no within-window
  power trace is aligned to a hop, a burst or an ALSA period.
- Thermal state: recorded as provenance, NOT controlled. Governors:
  uncontrolled, recorded at every mark.
- PSU conversion losses: excluded by the boundary definition (upstream of
  the meter).
- Detection accuracy: not re-measured. With the same windows and
  bit-identical logits, Stage 4's ledger carries over, as in Stage 6.
- Sub-experiment W (NPU wake-up): not re-run. The mechanism of the NPU's
  occasional short-gap suspends remains NOT established.
- The source of #56's ~1 A / 4.2–4.4 W spikes: still NOT identified.
- Hop intervals other than Stage 6's six regimes: not measured.
