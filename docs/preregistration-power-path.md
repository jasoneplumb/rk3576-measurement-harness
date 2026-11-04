# Pre-registration: does an instrumented power-path state track A0's wander under fixed CPU clocks? (issue #67)

**DRAFT — not registered, awaiting owner adjudication.** Nothing here binds
any run until this file is merged. Once merged, the rules are fixed; a change
would need a new, committed addendum. A result outside a prediction is a
finding, never a cue to adjust the protocol. A failed window is recorded as
failed; the one registered re-run exception is in "Re-run policy" below.

## Question and scope

Two sessions have now measured A0's block-timescale wander:

- **#67's drift session** (`docs/results-drift.md`): A0's within-block pairs
  disagreed by up to 120.6 mW and its windows spanned 196.2 mW, while C1000 —
  in the same session — repeated to ≤ 14.8 mW and spanned 40.9 mW.
- **The governor-pin session** (`docs/results-governor-pin.md`, #78): with the
  A72 at `performance`, A0's pairs disagreed by up to 154.8 mW, including
  80–90 mW between adjacent windows. `governor_verdict: not_supported`.

Two post-hoc looks at those 48 windows (issue #67 comment, 2026-11-03) narrowed
the field further, and are disclosed below. In the pinned windows **both** CPU
clusters sat at their maximum frequency for the whole window (the A53 at
2016 MHz with 0 transitions, unasked), the NPU at one clock and the DDR at one
operating point — and A0 still wandered. Thermal state did not track the
within-pair swings at the sensors' resolution.

What no session has instrumented is **the power path itself**: the
regulators' states and set points, and the USB devices' and controllers'
runtime power states. The board exposes both through sysfs without a new
instrument.

**The question, as this protocol will answer it:** with both CPU clusters
pinned at `performance` for the whole session, (1) does A0 still wander and
does C1000 still repeat, and (2) does any instrumented power-path state vary
with A0's window power?

- **Boundary 3 (whole-device at the board DC input), as wired on the bench.**
  Boundaries 1–2 remain NOT measured. The operator re-records the inline chain
  **and the USB peripheral set** before the first window.
- Energy is **host-integrated** from meter samples; figures are labeled
  "boundary 3, whole-device at the board DC input as wired; host-integrated
  from FNB58 samples".
- **No difference measured here is attributed to any subsystem.**
- **This design nominates; it cannot establish a cause.** The CPU pin is held
  constant, not manipulated as a condition, and no power-path state is
  manipulated. A power-path covariate that tracks A0's power is **nominated**;
  the registered next step for a nominated candidate is a session that
  controls it.

### Why this design

1. **Fix the CPU clocks by design, not by observation.** The A53's maximum in
   the governor-pin session was unasked and is unexplained. Pinning both
   policies makes "fixed CPU clocks" a registered condition, verified per
   window.
2. **Keep the wandering arm and the stable arm side by side.** #67's strongest
   fact is that C1000 stayed stable while A0 wandered over the same 2.6 h,
   which argues against a meter-only or supply-only explanation. Running both
   under the same pin tests whether that contrast survives fixed clocks, and
   gives every power-path covariate a stable-arm comparison.
3. **No per-window governor writes.** The pin is one condition for the whole
   session, set once before the first window and checked at every mark. That
   removes the switch-carryover question #75 had to declare.
4. **Alternating block orientation, as in #75,** so each arm has three
   bracketing pairs (~1,193 s apart) and three adjacent pairs (~398 s apart).

### Alternatives considered and rejected

1. **Pin only the A53 (A0, A53 `ondemand` vs `performance`).** Rejected: in the
   governor-pin session's pinned windows the A53 was already at maximum with 0
   transitions, so this would largely replicate a measured condition.
2. **A controlled thermal session (cooling on vs off).** Rejected for this
   step: the post-hoc look found the largest within-pair swings with no
   measurable thermal change (e.g. +154.8 mW at −0.15 °C). It stays available
   if a later result points back at thermal state.
3. **A second, independent meter as a cross-check.** Not available on the
   bench. #67's stable C1000 arm is this design's control for instrument and
   supply drift instead.
4. **Per-rail current sensing.** Not available on this board; regulators
   expose voltage, state and mode only.

## Decision: two arms, both CPU policies pinned, six blocks of alternating orientation, 24 windows of 240 s

**Registered:** arms **A0** (ALSA period 320 / buffer 3200, 20 ms) and **C1000**
(period 16000 / buffer 32000, 1 s), Stage 6's entry points unchanged with a
360 s run, as #67. **Both `policy0` (A53, CPUs 0–3) and `policy4` (A72, CPUs
4–7) at `performance` for the whole session.**

| Block | Windows, in order |
|---|---|
| 1, 3, 5 | A0, C1000, C1000, A0 |
| 2, 4, 6 | C1000, A0, A0, C1000 |

Per arm: three bracketing pairs and three adjacent pairs. About 2.6 h of
session time. A block is the atomic unit; truncation follows #67's rule.

## The pin

As #77's board command, extended to both policies and to tunables:

- **`sudo-check`**, then **`save`**: records each policy's governor **and every
  file in its `ondemand/` tunables directory**, once, before the first change;
  refuses if a saved original exists.
- **`set performance`** on both policies, read back, before the first window
  and **only then**.
- **`restore`**: writes each saved governor back, then each saved tunable,
  reads all of them back, and returns nonzero on any mismatch. It runs from the
  driver's trap on any exit. This closes the gap disclosed in
  `docs/results-governor-pin.md` (deviations 1–2), where restore covered the
  name only.

## Windows

As #67, driven by `scripts/fnb58_stage6_session.sh`, with one continuous FNB58
capture for the session: offset probe → arm launched detached → 45 s settle →
**instrumented start mark** → **240 s with no ssh to the board** → instrumented
end mark → offset probe → arm exit → 30 s gap. Tags
`path_b<block>_w<position>_<arm>`.

**No operator ssh between `SESSION_START` and `SESSION_END`;** the sshd journal
is read with `sudo` afterwards, and any in-window login other than an end
mark's own is disclosed, as #78 did.

### The extended mark

Each mark records everything #67's instrumented mark records
(`scripts/drift_mark.py`: timestamps first, cpufreq and devfreq, thermal zones,
network counters, a residency snapshot), **plus**, in the same ssh round trip:

1. **every regulator** under `/sys/class/regulator/`: `name`, `state`,
   `microvolts`, `opmode`, `num_users`;
2. **every USB device and controller** under `/sys/bus/usb/devices/` that has a
   `power/` directory: `power/control`, `power/runtime_status`,
   `power/runtime_active_time`, `power/runtime_suspended_time` (ms counters);
3. **the Wi-Fi device's** runtime power control and status.

Because the USB counters are cumulative, the delta between a window's two marks
gives each device's **in-window active share** over exactly the power window.

## Device under test

As #67 and #78: Radxa ROCK 4D SPI, Debian 12, kernel `6.1.84-13-rk2410-nocsf`,
board and host both at the commit that registers this file (or a later commit
changing no registered rule), clean, the host running from a detached
worktree at that commit. **One boot for all windows.** Audio daemons stopped
and held by one keeper ssh; mixer applied and guarded; ADC check before the
session; pipeline and capture pinned to CPUs 4–7.

**Peripherals: the #60 / #67 / #78 set exactly** — Wi-Fi AIC8800D80, optical
mouse, Synaptics touchpad, IBM keyboard and UltraNav hub, reSpeaker XVF3800,
USB hub; STEMMA speaker not connected. **The Plantronics C320-M headset found
on the board on 2026-11-03 is unplugged before the session**, and the USB set is
verified against this list at pre-flight.

## Registered rules

Per-window power, the per-window budget, the `[230, 270]` s bound and #67's ten
validity checks are reused **by import** from `scripts/drift_session_analyze.py`
(frozen). A new analyzer, `scripts/power_path_analyze.py`, adds only what is
registered here, and **must be written, tested and committed before the first
window**, with the extended mark and the board-command extension.

- **Eleventh check — the pin held at the marks:** both policies read
  `performance` at both marks.
- **Twelfth check — the power-path snapshot is complete:** both marks carry a
  regulator table and a USB table that are non-empty and name the same
  regulators and devices.
- **Block validity, pair differences (`u_arm`, `u_arm^br`, `u_arm^adj`), session
  range `R_arm` and `d_b = mean(A0) − mean(C1000)`**: as #78's definitions,
  with arms in place of conditions. The resolution rule is #67's,
  `max(u_a + u_b, 2·SD(d_b)/√n, u_block)`.
- **Pin share:** per window, the fraction of each policy's time-in-state at
  its maximum (A72 2208 MHz, A53 2016 MHz).
- **Power-path covariates, per window:**
  - **regulator events**: the number of regulators whose `state`,
    `microvolts` or `opmode` differs between the window's two marks;
  - **per-regulator set point**: each regulator's `microvolts` at the start
    mark;
  - **per-USB-device and per-controller active share**: Δ`runtime_active_time`
    / (Δ`runtime_active_time` + Δ`runtime_suspended_time`), when the
    denominator is positive.
- **The nomination rule.** A power-path covariate is **nominated** when it is
  **not constant across A0's valid windows** and its Spearman ρ with window
  power over **A0's** valid windows satisfies **|ρ| ≥ 0.80**. Every covariate's
  ρ (both arms) is reported with n and the total count of comparisons; no
  p-value is computed. A constant covariate cannot be nominated and is
  reported as constant.

## Predictions

Every threshold below is arithmetic on #67's and #78's published numbers,
which were all seen before this file.

- **P1, windows valid:** every attempted window valid under the twelve checks;
  ≥ 3 valid blocks.
- **P2, rail held:** ≥ 99 % of every window's samples ≥ 4.75 V.
- **P2b, the extended mark is cheap:** every mark's snapshot ≤ 1.0 s (#67's
  mark took ≤ 0.10 s; the extension adds a few hundred sysfs reads).
- **P3, the pin holds:** every valid window has a pin share ≥ **0.999** on both
  policies.
- **P4, A0 still wanders with both clusters pinned:** `u_A0` > **27.3 mW**.
  #78's pinned A0 reached 154.8 mW. FAIL ⇒ the wander did not reproduce, and
  P6's nominations are not read (`inconclusive_no_wander`).
- **P5, C1000 still repeats with both clusters pinned:** `u_C1000` ≤
  **14.8 mW** and `R_C1000` ≤ **40.9 mW**, #67's values for C1000 unpinned.
  FAIL is a finding: under fixed clocks the wander is **not** specific to the
  continuous arm, which points away from the pipeline's own activity and
  toward something both arms share.
- **P6, a power-path covariate tracks A0's power:** at least one covariate is
  nominated under the rule above. **This is the protocol's question, and either
  answer is a result.**
- **P7, the DDR and Wi-Fi stay quiet:** DDR at one operating point
  ≥ 99.9 % of every window; ≤ 1,000,000 B in-window traffic each direction —
  #78's P8 and P9, unchanged.

**Reported, not predicted:** thermal state per window and by arm, with the
~0.923 °C zone step stated; excursion duty (endogenous); `d_b` and its
resolution.

## Interpretation (fixed now)

**`path_verdict`** takes exactly one value, checked in order:

1. **`not_resolved`** — fewer than three valid blocks.
2. **`inconclusive_pin_failed`** — P3 FAIL.
3. **`inconclusive_no_wander`** — P4 FAIL.
4. **`nominated`** — P6 PASS. Each nominated covariate is a **candidate, not a
   cause**; the registered next step is a session that controls it (for a USB
   device: `power/control` held `on`, or the device removed; for a regulator:
   whatever the kernel allows, pre-registered separately).
5. **`none_nominated`** — P6 FAIL with the wander present. The wander is
   **outside every instrumented power-path state**, with both CPU clocks fixed.
   Together with #78 this is the strongest evidence yet for #67's second
   acceptance path — a residual irreducible at boundary 3 with this instrument
   — and the results document must say whether it meets that bar, not assume
   it.

P5's verdict is reported beside `path_verdict` and qualifies it: a P5 FAIL
means the same wander is present in both arms.

**The standing boundary-3 floor stays 27.3 mW** unless a later design earns a
lower one.

## Re-run policy

#67's, unchanged, with the pin failures counted as launch reasons: a window
that fails validity for an instrument, logging, launch, pin-held or
snapshot-completeness reason may be re-run once, immediately, in its own
position. **A window may never be re-run because of the value it measured**,
including a pin share below 0.999.

## Disclosures: what was seen before this file

- **All of #67** (registration, results, correlation study) and **all of #78**
  (registration #75, results, deviations, smoke record).
- **The two post-hoc looks on #67 (2026-11-03)** over both sessions' 48
  windows, in full:
  - thermal: per-arm ρ(power, temperature) +0.71 / +0.72 in #67 (session-time
    confounded: ρ(temperature, order) −0.82 / −0.89) and +0.10 / +0.14 in #78;
    within-block pairs ρ(Δpower, Δtemperature) +0.18 and +0.07, sign agreement
    5/12 and 6/11;
  - A53: in all 12 pinned #78 windows `policy0` averaged 2016.0 MHz with 0
    transitions/s; in OD windows 56–61 transitions/s, ~1.2 GHz. Not
    explained.
- **A read-only probe of the board's power-path sysfs (2026-11-03)**, which
  shaped the extended mark: regulator names, states, set points and modes; USB
  runtime-PM controls and counters; Wi-Fi power control `on`; no
  `power_supply` class. It also found the **Plantronics C320-M headset**,
  connected after #78's session, and a reSpeaker re-enumeration at about the
  same time.
- **No window of this protocol has run.** One tooling smoke is allowed before
  the first window (≥ 60 s logged, the full save → pin → mark → restore path
  with tunables read back, one short arm); it is not data and is disclosed.

## Coverage — NOT measured

- **Boundaries 1 and 2: NOT measured.** Regulators expose voltages, states and
  modes, **not currents**; nothing here is per-rail energy.
- **Causation: NOT established**, by construction.
- **CPU frequency as a variable: NOT varied** — held at maximum on both
  clusters.
- **USB device power states are observed, not controlled.**
- **PMIC-internal modes not exposed through sysfs: NOT measured.**
- **Supply-side behaviour upstream of the meter: NOT measured;** C1000 is the
  stable-arm control.
- **Thermal: observed at the marks only**, ~0.923 °C per zone.
- **Per-inference energy, instrument calibration, meter self-consumption,
  ambient temperature: NOT measured or characterized**, as before.
- **Arms other than A0 and C1000, and window lengths other than 240 s: NOT
  measured.**
