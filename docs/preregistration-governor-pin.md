# Pre-registration: does pinning the A72 governor remove A0's block-timescale wander? (issue #67)

Registered on owner adjudication (2026-11-01) and merged before any measured
window. The owner also confirmed that the two-arm floor follow-up is **not**
folded into this session (alternative 1 below stays rejected for this step).
The rules here are fixed; a change would need a new, committed addendum. A
result outside a prediction is a finding, never a cue to adjust the protocol. A failed window is recorded as
failed; the one registered re-run exception is in "Re-run policy" below.

## Question and scope

#67's registered session (`docs/results-drift.md`, PR #73, corrected by #74)
ran 24 windows of 240 s in six A0 / C1000 / C1000 / A0 blocks and found:

- **The drift is concentrated in the continuous arm.** C1000's within-block
  pairs agreed to 3.5–14.8 mW and its twelve windows spanned 40.9 mW. A0's
  pairs disagreed by up to **120.6 mW** (67.2, 43.1, 7.4, 19.5, 120.6,
  25.5 mW) and its twelve windows spanned **196.2 mW**.
- **The A72 governor is nominated, not evidenced.** P6's A72 clause failed
  only in A0 pairs; its DDR clause failed only in C1000 windows. Within A0,
  the five lowest-power windows (3.19–3.24 W) all had the A72 cluster at a
  2,044 MHz mean frequency; six of the other seven had a lower mean
  (1,827–2,025 MHz). That is an association: unmanipulated, n = 12, and
  confounded with session time, since the low group sits mostly in blocks
  4–6.
- **A declared confound it could not separate.** A0's pair bracketed each
  block (positions 1 and 4, about 1,193 s apart start-to-start), while
  C1000's pair was adjacent (positions 2 and 3, about 398 s apart). Within a
  block, "A0 wanders" and "a wider separation wanders" were therefore the
  same observation.
- **The registered next step** is "a root-enabled session that controls the
  A72 governor", pre-registered separately. This is that registration.
  Disclosure 9 of the results (#74) established that the board has had
  passwordless `sudo` since #41, so the session needs no new access.

**The question, as this protocol will answer it:** with everything else held
as in #67, does **pinning the A72 cpufreq policy at the `performance`
governor** remove A0's within-block wander, while the same arm under
`ondemand`, interleaved in the same session, still shows it? And is the
answer the same at both pair separations, so the separation confound is
**measured** here rather than declared?

- **Boundary 3 (whole-device at the board DC input), as wired on the bench.**
  Boundaries 1–2 remain NOT measured. The operator re-records the inline
  chain **before the first window**, as in #67.
- Energy is **host-integrated** from meter samples. Power figures are labeled
  "boundary 3, whole-device at the board DC input as wired; host-integrated
  from FNB58 samples".
- **No difference measured here is attributed to any subsystem.** A
  difference between the two conditions is the effect of *the manipulation*
  on whole-device power, not the CPU's power.
- **What this design can establish, stated as its limit in advance.** It
  manipulates one thing — the `policy4` governor — so a difference in
  within-block repeatability between the conditions is an **effect of that
  manipulation**, at this n, on one boot. It cannot say *which part* of the
  manipulation acts: `performance` both removes the frequency trajectory and
  stops `ondemand`'s own sampling work. Those two are not separated here, and
  no sentence of the form "the drift is caused by frequency changes" is
  licensed.

### Why this design

1. **Control, not observation.** #67's interpretation rules say a nominated
   candidate is still not a cause and that the next step for one is a
   session that controls it. The cheapest control is the one already tested
   on this board: #41 set `policy4` to `performance` and restored it, with
   every change saved first (`scripts/resnet50_ddr_board.sh`), and every one
   of its 3,600 calls ran at 2208 MHz.
2. **A0 only, under both governors.** The drift sat in A0; C1000 repeated to
   ≤ 14.8 mW unpinned. Holding the arm fixed and varying only the governor
   makes the comparison the manipulation and nothing else.
3. **An in-session positive control.** #67's own problem is that sessions
   differ. "A0 wandered last session and is stable pinned this session" would
   compare across sessions, which is exactly the comparison #67 showed is
   unreliable. So the unpinned condition runs **interleaved in the same
   session**, and the test counts only if it reproduces the wander (P4).
4. **Alternating block orientation.** Odd blocks run (OD, PF, PF, OD); even
   blocks run (PF, OD, OD, PF). Each condition then contributes **three
   bracketing pairs and three adjacent pairs**, so its within-block
   repeatability is measured at both separations. The same alternation puts
   each condition in the outer positions in half the blocks and the inner
   positions in the other half, which also turns #67's declared
   "non-linear position effect" into something this design can see.

### Alternatives considered and rejected

1. **Repeat #67's A0 / C1000 design with `policy4` pinned throughout.**
   Rejected *as this step*: it has no in-session unpinned condition, so a
   stable result could not be told apart from a session that happens not to
   wander. It is the registered follow-up to a `supported` verdict (see
   "Interpretation"), because it is the design that would demonstrate a
   lower floor for a two-arm comparison.
2. **Four conditions (A0 and C1000, each under both governors).** Rejected:
   at 24 windows it halves the A0 pairs per condition, and the C1000
   conditions answer a question #67 already answered (C1000 does not wander
   unpinned).
3. **Pin `policy4` at a fixed lower frequency** (`scaling_min_freq =
   scaling_max_freq`). Rejected for this step: it is not the tested path.
   `performance` is #41's, and 2208 MHz is the frequency the A72 already
   occupies most of the time under this load (#67's lowest-power A0 windows
   averaged 2,044 MHz). A frequency sweep is a different question.
4. **Change the A53 policy too.** Rejected: the pipeline and capture are
   pinned to CPUs 4–7, and only the A72 governor was nominated. `policy0`
   stays `ondemand` and is recorded at every mark, and that limit is declared
   in the coverage map.
5. **Longer windows to test #67's finding 5 (the 600 s timescale
   hypothesis).** Rejected: it changes a second variable. That hypothesis
   stays untested and is listed in the coverage map.

## Decision: one arm, two conditions, six blocks of alternating orientation, 24 windows of 240 s

**Registered:** arm **A0** (ALSA period 320 / buffer 3200 samples, 20 ms,
every frame computed on arrival) under two conditions:

| Condition | `policy4` (CPUs 4–7, A72) | `policy0` (CPUs 0–3, A53) | DDR, NPU, GPU |
|---|---|---|---|
| **OD** | `ondemand` (the #67 condition) | `ondemand`, untouched | defaults, untouched |
| **PF** | `performance` (2208 MHz) | `ondemand`, untouched | defaults, untouched |

**Schedule.** It is fixed now, not seeded:

| Block | Windows, in order |
|---|---|
| 1, 3, 5 | OD, PF, PF, OD |
| 2, 4, 6 | PF, OD, OD, PF |

There are 24 windows of 240 s on one boot, about 2.6 h of session time,
which matches #67 and #60. Per condition, that gives six within-block pairs:

| Condition | Bracketing pairs (positions 1 & 4, ~1,193 s apart) | Adjacent pairs (positions 2 & 3, ~398 s apart) |
|---|---|---|
| OD | blocks 1, 3, 5 | blocks 2, 4, 6 |
| PF | blocks 2, 4, 6 | blocks 1, 3, 5 |

Arm order is not randomised, for #67's reason: the X/Y/Y/X sequence is what
makes a paired difference first-order insensitive to a linear trend inside
the block.

**Graceful truncation**, as #67 registered it: a block is the atomic unit.
If the board loses power, the session ends at the last complete block.
Incomplete blocks contribute their windows to the per-window tables and
nothing to any block statistic. **Truncation costs balance:** five blocks
leave one condition with three bracketing pairs and two adjacent, and the
other the reverse. The by-separation report states the counts that were
reached.

## The manipulation

All writes go through `sudo -n tee`, the mechanism #41 used. The protocol
makes exactly one write: **`/sys/devices/system/cpu/cpufreq/policy4/scaling_governor`.**

- **`sudo-check`** before anything else verifies non-interactive `sudo` for
  that write.
- **`save`** records the original `policy4` governor once, before the first
  change, to a plain file on the board. If a saved file already exists,
  `save` refuses to overwrite it, so a crash cannot leave a pinned value
  recorded as the "original".
- **`set <governor>`** writes the governor and reads it back. It returns
  failure unless the read-back equals the requested value. Each call appends
  one JSON line, `{utc, monotonic_s, requested, read_back}`, to the session's
  governor log.
- **`restore`** writes the saved original back and verifies it. It runs from
  a host-side `trap` on any exit of the driver (success, abort or interrupt)
  and is re-run by hand after `SESSION_END`, with the read-back recorded.

**Every window begins with a governor write, including OD windows whose
predecessor was also OD.** The write-and-verify step is therefore the same
in both conditions, so the act of writing is not confounded with the
condition. The write happens **before** the pre-window offset probe and
the arm launch, so at least the 45 s settle separates any switch from the
start mark.

**Switch carryover is declared, not assumed away.** In every block,
positions 1, 2 and 4 follow a condition switch and position 3 does not. The
block boundaries are switches too, because of the alternating orientation.
Each adjacent pair (positions 2 and 3) therefore compares one post-switch
window with one non-switch window. Any carryover (thermal or residency) can
only **widen** the adjacent pairs, so it makes P5 more conservative, never
less. The per-window governor log lets the results show which windows
followed a switch.

## Windows

Per window, driven by `scripts/fnb58_stage6_session.sh` with #67's extension
points plus one new one (below), and the FNB58 logger already running: **one
continuous capture for the whole session**, as #56, #60 and #67 did.

0. **governor `set <condition>` with read-back** (new);
1. offset probe → `<tag>_offsets.json`;
2. arm A0 launched **detached** on the board,
   `kws_stage6_board.sh arm A0 <dir> 360` as in #67;
3. 45 s settle;
4. **instrumented start mark** (`scripts/drift_mark.py`, unchanged from #67);
5. **240 s with no ssh to the board at all**;
6. **instrumented end mark**;
7. offset probe into the **same** file (n ≥ 2 required);
8. wait for the arm to exit; 30 s before the next window.

Tags are `gov_b<block>_w<position>_<condition>`, with condition `OD` or `PF`,
unique and ordered.

**No operator ssh to the board between `SESSION_START` and `SESSION_END`.**
#67's disclosure 1 records a status check that landed inside a measured
window. Any check during this session is host-side only: the driver log,
the capture's growth and `hid.enumerate()`. **After `SESSION_END`, the
board's sshd journal is read with `sudo`.** Every login strictly inside a
window's marks is listed in the results document. #67's handling applies to
any such login: the window is retained and disclosed with a bounded effect,
never excluded, since excluding it would be choosing data.

## Device under test (fixed for all windows)

Everything is as in #67's registration, except the governor line and the
corrected access statement:

- Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`. The board copy is synced clean by git bundle to
  the commit that registers this file, or to a later commit that changes no
  registered rule. **One boot for all windows**, recorded with `uptime -s`.
- **Access:** passwordless `sudo` (the `radxa` user is in the `sudo` group,
  as #41 used and #74 recorded). Used only for the governor write, its
  restore, and the post-session journal read.
- **Audio daemons, mixer, ADC check, CPU pinning (pipeline and capture on
  4–7), peripherals, model, runtime, capture binary and detector
  parameters:** identical to #67, with SHA256s re-verified before the
  session. The STEMMA speaker is not connected, as in #67.
- **Governors:** `policy4` per the condition, set per window as above.
  `policy0` stays `ondemand`. The NPU, GPU, VOP and DDR (`dmc_ondemand`)
  keep their defaults, and all are recorded at every mark.
- **Bench host:** `caffeinate -dimsu` for the whole session; the logger runs
  under the scratch venv with `hidapi==0.15.0`.
- **Known instrument failure mode:** as in #67. Presence is checked with
  `hid.enumerate()` only.

## Registered rules

Per-window power, the per-window budget `2·u_offset/T + gap fraction +
CRC-bad fraction`, the `[230, 270]` s window bound, the instrumented mark and
**#67's ten validity checks** are reused **by import** from
`scripts/drift_session_analyze.py` (`2c4aeda`). That file is frozen by its
own registration, so it is not edited. `scripts/drift_correlate.py` is
reused unchanged for the covariates.

**New analyzer:** `scripts/governor_pin_analyze.py` imports that machinery
and implements only what is new here. Its header constants are part of this
registration. Like #71 for #67, **it must be written, tested and committed
before the first window, together with the board and driver changes below.
Nothing in it may change after the first window.**

**New tooling, committed before the first window:**

- `scripts/governor_pin_board.sh`, with the subcommands `sudo-check`,
  `save`, `set <governor>`, `restore` and `journal <from> <to>`, as specified
  under "The manipulation";
- one new extension point in `scripts/fnb58_stage6_session.sh`, `GOV_CMD`.
  Unset, the driver reproduces #60 and #67 exactly: two-field
  `<pass>:<arm>` specs, tags `${TAG_PREFIX}<pass>_<arm>`. **When set,** the
  parsing changes as follows:
  - every spec must have exactly three colon-separated fields,
    `<pass>:<arm>:<condition>` (for example `b1_w1:A0:OD`), and any other
    shape is refused before `SESSION_START`;
  - the **first** field is the pass, the **second** the arm, the **third**
    the condition. The driver's existing `${spec%%:*}` / `${spec##*:}`
    split is not used, because it would bind the arm to the last field;
  - the board commands (`arm-start`, `arm-wait`, `arm-stop`) receive the
    **arm** (`A0`), never the condition;
  - the tag is `${TAG_PREFIX}<pass>_<condition>`, which gives the
    registered `gov_b<block>_w<position>_<condition>`;
  - the condition maps to the governor written at step 0: `OD` →
    `ondemand`, `PF` → `performance`. Any other condition is refused
    before `SESSION_START`;
- the driver's host-side `trap` that calls `restore` on any exit.

**Definitions:**

- **The eleventh validity check — governor held at the marks.** At both
  instrumented marks, `cpufreq.policy4.governor` reads the window's
  condition (`ondemand` for OD, `performance` for PF), and the governor log
  shows that window's step-0 write with a matching read-back. A window
  failing it is invalid: its condition is not known to have held.
- **Block validity:** all four windows valid.
- **Pair difference:** for condition *c* in valid block *b*,
  `p_{c,b} = |P(window i) − P(window j)|` over *c*'s two windows. Each pair
  is labeled **bracketing** (positions 1 and 4) or **adjacent** (positions 2
  and 3).
- **`u_c`:** the largest `p_{c,b}` over the valid blocks, for each
  condition. This is #67's `u_block`, evaluated per condition instead of
  over both arms.
- **`u_c^br` and `u_c^adj`:** the same maximum restricted to bracketing and
  to adjacent pairs. These are the separation breakdown.
- **Session range `R_c`:** the maximum minus the minimum window power over
  condition *c*'s valid windows in valid blocks.
- **The block difference:** `d_b = mean(PF windows of b) − mean(OD windows
  of b)`. Its sign convention is "pinned minus unpinned".
- **The resolution rule for `d_b`:** #67's, unchanged —
  `max(u_a + u_b, 2·SD(d_b)/√n_blocks, u_block)`, where `u_block =
  max(u_OD, u_PF)`. It falls back to `max(u_a + u_b, u_block)` below three
  valid blocks.
- **Manipulation share:** for each window, `a72_max_khz_share`, the fraction
  of the window's `policy4` time-in-state at 2208 MHz. It comes from the
  delta of the two marks' residency snapshots, which is
  `drift_correlate.covariates()` unchanged.

## Predictions

Drafted before any window of this protocol, with every threshold
pre-committed. Each threshold is arithmetic on #67's published numbers,
which were all seen before this file (see "Disclosures").

- **P1, windows valid:** every attempted window is valid under the eleven
  checks, and at least three blocks are valid.
- **P2, rail held:** in every window, at least 99 % of samples read
  ≥ 4.75 V.
- **P2b, the instrumented mark is cheap:** every mark's snapshot completes
  in ≤ 1.0 s, as #67 registered. It measured at most 0.0992 s.
- **P3, the manipulation holds:** every valid PF window has
  `a72_max_khz_share` ≥ **0.999**. OD windows are reported, not predicted.
  #67 measured A0's mean at 1,827–2,044 MHz, so OD is expected to fall
  below 0.999, and the results report it.
  - **FAIL** means the pin does not hold under this load (for example,
    thermal throttling below 2208 MHz). That is a finding about the
    manipulation. Every later verdict is then reported against the share
    that was actually achieved, and `governor_verdict` reads
    `inconclusive_pin_failed`.
- **P4, positive control — the wander reproduces unpinned:** `u_OD` >
  **27.3 mW**, the standing floor. In #67, A0's within-block pairs exceeded
  it in 3 of 6 blocks.
  - **FAIL** means the unpinned condition did not wander enough in this
    session to test whether pinning removes it. The verdict is
    `inconclusive_no_wander`. The governor is then **neither supported nor
    eliminated**, and the PF figures are reported as descriptive only.
- **P5, the main test — pinned A0 repeats like a non-wandering arm:** `u_PF`
  ≤ **14.8 mW**, the worst within-block pair of C1000, the arm #67 found
  stable at this timescale. **And** `R_PF` ≤ **40.9 mW**, C1000's 12-window
  session range in #67. Both clauses must pass.
  - Because `u_PF` is a maximum over **both** separations, a PASS requires
    the pinned arm to repeat at the bracketing separation where #67's A0
    failed. That is what measures the separation confound rather than
    declaring it.
- **P6, the separation breakdown:** `u_c^br` and `u_c^adj` are **reported
  for both conditions, with the pair counts**. They are not predicted: #67
  has no adjacent A0 pair at all, so there is no honest prior. The reading
  rule is fixed now:
  - if `u_OD^adj` > 27.3 mW, the unpinned wander appears even between
    adjacent windows, so it is not a product of the wider separation;
  - if `u_OD^adj` ≤ 14.8 mW and `u_OD^br` > 27.3 mW, the wander needs the
    wider separation, which is consistent with #67's finding 5 (a
    few-minute timescale) and is reported as such;
  - anything else is reported with its numbers and no reading.
- **P7, the direction of the effect:** mean `d_b` < 0, i.e. pinned A0 draws
  **less** than unpinned A0. This follows from #67's association: the
  lower-power A0 windows were the ones with the A72 nearer its maximum.
  - Resolution under the rule above is **reported, not predicted**. While
    `u_OD` carries the wander that P4 requires, `u_block` will usually exceed
    the effect, which is the honest consequence of interleaving a wandering
    condition.
  - **FAIL** (mean `d_b` ≥ 0) is a finding: #67's association does not hold
    in the direction it suggested.
- **P8, the DDR held:** in every valid window, the DDR sits at one operating
  point for ≥ 99.9 % of the window. This is #67's P6 DDR clause, unchanged.
  #67 failed it only in C1000 windows, so A0 is expected to pass.
  - **FAIL** puts a second governor in play inside this design. It is
    disclosed beside P5's verdict and does not alter it.
- **P9, Wi-Fi quiet:** every valid window's in-window traffic on non-loopback
  interfaces is ≤ **1,000,000 bytes** in each direction, as #67's P8.

**Reported, not predicted:** each window's mean thermal-zone temperature, by
condition. Pinning may warm the A72 cluster, so thermal state is the
first-order confound of the manipulation itself. It is reported per window
and per condition beside the power. **No stability threshold is
registered:** #67's disclosure 2 showed that its 1.0 °C threshold sits at
13 quantization steps of the window mean (zones step ~0.923 °C; the
two-reading, six-zone mean steps ~0.077 °C), so a pass or fail at that
resolution is not evidence. Also reported: each window's ≥ 4.0 W excursion
duty, which is endogenous as #67 said, and Spearman ρ of window power
against thermal state, within each condition, with n and no p-value.

## Interpretation (fixed now)

**`governor_verdict`** takes exactly one of five registered values, checked
in this order:

1. **`not_resolved`** — fewer than three valid blocks.
2. **`inconclusive_pin_failed`** — P3 FAIL.
3. **`inconclusive_no_wander`** — P4 FAIL.
4. **`supported`** — P3 and P4 PASS and P5 PASS (both clauses).
   Pinning `policy4` at `performance` removed A0's within-block wander at
   both separations, while the same arm, interleaved unpinned in the same
   session, still showed it. This is an **effect of the manipulation**, at
   n = 6 blocks on one boot.
   - **It names a source in the sense #67 asks for**, the A72 cpufreq
     governor's behavior, without separating frequency from governor
     activity (see "Question and scope").
   - **It does not demonstrate a lower floor for a two-arm comparison.** A
     lower floor needs two different arms, both pinned. The registered
     follow-up is #67's A0 / C1000 blocked design rerun with `policy4`
     pinned throughout. **#67 stays open until that follow-up runs.**
5. **`not_supported`** — P3 and P4 PASS and P5 FAIL. A0 wandered beyond
   the stable-arm bound even with the governor pinned. The governor is
   **eliminated as the sole source** of the wander at this timescale. It may
   still contribute; the residual is reported as `u_PF` against `u_OD`. The
   candidate list returns to what remains: thermal state, the uncontrolled
   A53 policy, and whatever the excursions reflect.

**Further rules:**

- **P1 FAIL with at least three valid blocks** does not block a verdict. The
  invalid windows and their checks are disclosed, and every statistic uses
  valid blocks only.
- **P2 FAIL** impugns the instrument chain, as in #67. Any verdict is
  reported with that failure beside it.
- **A null does not become a method failure.** The method was adopted in
  #56 and spent in #60 and #67.
- **The standing floor for boundary-3 comparisons across windows stays
  27.3 mW** (#60's, confirmed by #67) whatever this session measures. This
  design compares one arm with itself, so it does not earn a floor for
  comparisons between arms.

## Re-run policy (registered now, before any window)

#67's policy applies unchanged, with one addition: **a failed governor write
or read-back at step 0 is a launch reason.** A window may be re-run once,
within the same boot, immediately, in its own position in its own block.
The failed attempt is disclosed. A re-run that displaces the block's order
invalidates the block for the block statistics.

**A window may never be re-run because of the value it measured.** That
includes its `a72_max_khz_share`: a pin that fails to hold is P3's finding,
not a reason to re-run. A second failure of the same window ends that
block. A board power loss ends the session at the last complete block. A
reboot also resets the governor, so no window after it could be comparable,
and none is collected.

## Disclosures: what was seen before this file

- **All of #67:** its registration (`docs/preregistration-drift.md`, #70),
  its results (`docs/results-drift.md`, #73, with #74's correction), and the
  correlation study (#69). This includes every per-window power, every
  within-block pair, the A72 association table and the two arms' ranges.
  **Every threshold above is derived from those numbers.**
- **#41's governor manipulation** (`docs/preregistration-resnet50-ddr.md`,
  `docs/results-resnet50-ddr.md`): `performance` on `policy4` held 2208 MHz
  on every one of 3,600 calls and removed #24's `ondemand` dips. That was
  under a ResNet50 load, not this one, so P3 is a real prediction here.
- **All of #60 and #56**, as #67's registration disclosed.
- **#67's tooling smoke** read 90 mW below #60's A0. #67's results place it
  inside A0's own 196 mW range.
- **No window of this protocol has run.** One tooling smoke is allowed
  before the first window: at least 60 s logged, one `sudo-check`, one
  `set performance` / `set ondemand` / `restore` round trip with read-backs,
  instrumented marks and one short A0 arm. It is **not data**; it is
  disclosed in the results document, and any tooling change it forces is
  committed before the first window.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured. Boundary 2 (subsystem
  energy): NOT measured.** No difference is attributed to the CPU, the NPU,
  the DDR, the card or any other subsystem.
- **Mechanism within the manipulation: NOT separated.** `performance`
  changes both the A72 frequency trajectory and `ondemand`'s own sampling
  activity. Neither is isolated.
- **Other pinned frequencies: NOT measured.** Only 2208 MHz (`performance`)
  is tested.
- **The A53 policy (`policy0`): NOT controlled.** It is `ondemand` in both
  conditions and recorded at every mark.
- **DDR, NPU, GPU and VOP governors: NOT controlled.** They are recorded,
  and P8 checks the DDR.
- **A lower floor for a two-arm comparison: NOT measured** by this design;
  that is the registered follow-up to `supported`.
- **Arms other than A0: NOT measured.** #66's ordering question is not
  answered here.
- **The 600 s timescale hypothesis (#67 finding 5): NOT tested.** Windows
  stay at 240 s.
- **Per-inference energy: NOT measured.** Every figure is average power ×
  duration.
- **Instrument calibration and meter self-consumption: NOT characterized**,
  as in #67.
- **Ambient temperature: NOT measured.** The meter's internal temperature
  is a bench-side proxy, labeled as such.
- **Thermal zone calibration and placement: NOT characterized.** Readings
  are the kernel's, at ~0.923 °C resolution per zone.
- **Sub-second alignment: not claimed.** No excursion event is aligned to a
  governor transition, a hop or an ALSA period.
- **The source of the ≥ 4.0 W excursions: still NOT identified** (open since
  #56).
- **Detection accuracy: not re-measured.** With bit-identical logits,
  Stage 4's ledger carries over. The pin changes the timing of the
  computation, not its arithmetic, and the offline recompute checks that per
  run, as in #67.
