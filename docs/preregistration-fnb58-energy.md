# Pre-registration: automated whole-device energy via FNB58 (issue #56)

Committed and pushed before any measured window. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed window is recorded as failed; the one registered re-run exception is
in "Re-run policy" below.

## Question and scope

Stage 5 (#33, `docs/results-kws-stage5.md`) measured boundary-3 whole-device
energy with a DROK meter read by eye: ΔAh between board-logged marks, energy
derived as ΔAh × V̄ from three spot reads, read slop ±10 s/boundary dominating
a ~1.6–2% budget. This experiment re-measures the same three conditions with
the FNIRSI FNB58 (sn 0ACE09F574F1) inline at the board's DC input and its
data port on the bench host, logged automatically at 100 samples/s by
`scripts/fnb58_logger.py` (#55/#57) — no operator reads, no ssh to the board
at window boundaries beyond the mark itself.

Two registered questions:
1. **Method:** does automated FNB58 logging reproduce Stage 5's resolved
   results with a smaller budget (`method_adopted`)?
2. **Consistency:** does the FNB58's idle figure agree with the DROK's within
   a cross-instrument tolerance (`instrument_consistent`)?

- **Boundary 3 (whole-device at the board DC input), as wired on the bench.**
  Boundaries 1–2 remain NOT measured. The operator records the inline chain
  (which meters sit between supply and board, in order) before E1; meter
  self-consumption downstream of the supply is part of the boundary as wired.
- Energy is **host-integrated** from meter samples (the FNB58 exposes no
  energy register). Power figures are labeled "boundary 3, whole-device at
  the board DC input as wired; host-integrated from FNB58 samples".
- Meter absolute calibration is NOT characterized; manufacturer spec only.
  Within-session increments are unaffected to first order.

## Instrument and clock domains

- **Sampling:** 100 samples/s nominal, four samples per USB packet sharing
  one host `time.time_ns()` packet timestamp (~40 ms cadence). On ≥1750 s
  windows this shared-timestamp quantization is negligible; it is the reason
  no sub-second alignment is claimed.
- **Integrity:** every packet carries a CRC-8 verified by the logger
  (confirmed live, PR #57). CRC-bad packets are excluded from integration
  and counted (registered bound below).
- **Clock domains:** meter sample clock (nominal, device-internal); host
  wall clock (`packet_ns`); board wall clock (mark UTC) and
  `CLOCK_MONOTONIC`. Windows are defined by board marks mapped to host time
  with a **measured** offset: `scripts/host_board_clock_offset.py` bounds
  board−host by ssh RTT (offset = board − midpoint, uncertainty = RTT/2),
  run **before and after every window**; the analyzer uses the median and
  requires each uncertainty ≤ 0.5 s and spread ≤ 0.5 s. At 2 × 0.5 s on an
  1800 s window the alignment term is ≤ 0.056% — replacing Stage 5's ±10 s
  read slop (±1.1%).
- **Known instrument failure:** the meter's USB stack wedges if a session
  writes without reading (PR #57); presence checks are `hid.enumerate()`
  only. A mid-window wedge surfaces as a coverage failure (window invalid).

## Device under test (fixed for all windows)

ROCK 4D (RK3576) at the commit that adds this file (or a later commit
changing no registered rule), board copy `~/rk3576-harness` synced clean,
Debian 12, kernel `6.1.84-13-rk2410-nocsf`, one boot for all windows, boot
time recorded. Peripheral set as Stage 5 and identical across windows:
Wi-Fi (power save off), optical mouse, Synaptics touchpad module, IBM USB
keyboard, reSpeaker XVF3800 (idle). CPU governor `ondemand` (snapshots at
marks are provenance, not control). The bench host runs `caffeinate` for the
whole session so logging never pauses.

## Windows (in this order; nominal 1800 s mark-to-mark on the board clock)

| Window | Condition | Procedure |
|---|---|---|
| E1 | Idle, boot default | No pipeline; no user ssh session held between marks (Stage 5 finding 3: boot default = greeter PipeWire pair only) |
| E2 | Continuous listening | Stage 4b-equivalent live pipeline (`scripts/live_eval.py --cpus 4-7 --mode run --backend rknn --model artifacts/kws_logits_rk3576.rknn --source alsa`, ES8388 resolved by name, registered mixer + guard, user audio units stopped, ADC non-zero check, keeper ssh), launched detached to bracket the window; verified alive at the end mark |
| E3 | Idle, user audio units stopped | As E1 plus the keeper ssh session holding the stopped units (present in E2 and E3, absent in E1 — the Stage 5 configuration, kept for comparability) |

Per window: offset probe → board `scripts/kws_stage5_board.sh mark
<label>_start` → ≥1800 s untouched (logger already running on the host,
started before E1 with `--duration 0`, one capture file per window or one
continuous file) → `mark <label>_end` → offset probe. Marks are the only
board ssh between boundaries; their perturbation is at the edges, as in
Stage 5. Labels: `fe1_start/fe1_end`, `fe2_start/fe2_end`,
`fe3_start/fe3_end`.

## Registered rules (implemented in `scripts/fnb58_energy_analyze.py`)

Constants are in the analyzer header and are part of this registration.

- **Packet power:** mean v×a of the packet's CRC-valid samples at its host
  timestamp. CRC-bad packets are excluded and counted.
- **Energy:** trapezoidal integral over consecutive packets with spacing
  ≤ 0.5 s; larger spacings and uncovered window edges contribute no energy
  and count as gap time. **Mean power = energy / covered time; window energy
  = mean power × window length.** Gaps enter the budget; they are never
  filled with data.
- **Uncertainty per window (relative):** 2×u_offset/T + gap fraction +
  CRC-bad fraction. Increments add uncertainties worst-case; a difference
  smaller than its uncertainty is **not resolved**.
- **Validity of a window:** logger stop record present (clean capture);
  window length in [1750, 2100] s; coverage ≥ 99%; CRC-bad ≤ 0.1% of
  packets; both offset probes with uncertainty ≤ 0.5 s and spread ≤ 0.5 s;
  both offset probes present (a lone probe has spread 0 and does not count
  as bracketing); marks present; one boot. An invalid window is reported as
  such; its predictions are still evaluated.

## Predictions

Drafted before any measured window of this protocol. P1 and P4 are informed
by prior observations (disclosed below); they are predictions of the
windowed, integrated condition, which no run has yet produced.

- **P1, idle in band:** 2.5 W ≤ mean power(E1) ≤ 3.5 W.
- **P2, pipeline resolved:** mean power(E2) − mean power(E3) ≥ 0.1 W and
  larger than its combined uncertainty.
- **P3, rail held:** ≥ 99% of E2's samples read ≥ 4.75 V.
- **P4, cross-instrument consistency:** |mean power(E1) − 2.978 W| ≤ 0.30 W
  (Stage 5's derived E1, DROK).
- **P5, sampling health:** every window has coverage ≥ 99% and CRC-bad
  ≤ 0.1%.

## Interpretation (fixed now)

- **#56 is answered** when all three windows are valid and P1–P5 each
  resolve (`question_answered`).
- **`method_adopted`** iff all three windows are valid and P1, P2 and P5
  PASS: automated FNB58 logging replaces operator-read ΔAh for boundary-3
  work from then on. (An invalid window means the method did not demonstrate
  itself, whatever the predictions say.)
- **`instrument_consistent`** iff P4 PASS. A P4 FAIL with P1/P2/P5 PASS is a
  cross-instrument discrepancy finding (different meter, different boot,
  different negotiated rail — FNB58 sessions have read ~5.10 V where the
  DROK read ~4.94 V inline), documented, not a method failure.
- A P2 FAIL (increment unresolved) with a budget ≤ 0.2% would be a real
  finding about the pipeline's cost, not the instrument; it would be
  documented against Stage 5's +0.304 ± 0.116 W.

## Re-run policy (registered now, before any window)

A window that fails **validity** for an instrument/logging reason (meter
wedge, logger crash, coverage or offset failure) may be re-run **once**,
after a data-cable replug if wedged, with the failed attempt disclosed in
the results document. A window may never be re-run because of the value it
measured. Any second failure ends the session; the residual is documented
and a follow-up filed.

## Disclosures: what was seen before this file

- **All of Stage 5** (`docs/results-kws-stage5.md`): E1 2.978 ± 0.048 W,
  E2 3.270 ± 0.064 W, E3 2.965 ± 0.052 W, E2−E3 +0.304 ± 0.116 W.
- **FNB58 spot captures at board idle** (2026-10-29/30, 3–5 s, not windowed):
  5.099–5.100 V, 0.573–0.576 A, 2.92–2.94 W mean. P1 and P4 partly retrodict
  these; the 1800 s integrated windows are what is new.
- **PR #57's live smoke:** 508 samples/5 s, 0 CRC-bad packets — the basis of
  the CRC and sampling-health rules.
- **Two meter wedges** (2026-10-30), both from probe writes without reads —
  the basis of the re-run policy and the enumerate-only rule.
- No window of this protocol has run. A tooling smoke (one ≥ 60 s logged
  interval with marks and offset probes, to shake out the end-to-end path)
  is allowed before E1; it is not data and will be disclosed in the results
  document, with any tooling change it causes committed before E1.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured.** **Boundary 2
  (subsystem energy): NOT measured** (no rail sensing).
- Per-inference energy: NOT measured; any per-window figure is average power
  × duration, nothing finer.
- Instrument absolute calibration: NOT characterized (manufacturer spec);
  meter self-consumption: NOT characterized (part of the boundary as wired).
- The meter's internal sample clock vs host time: not characterized beyond
  the shared packet timestamps; no sub-second alignment is claimed.
- PSU conversion losses: excluded by the boundary definition.
- Duty-cycled conditions (Stage 6 regimes): not re-measured here.
