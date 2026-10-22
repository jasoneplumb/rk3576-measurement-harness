# Pre-registration: Stage 5 — whole-device energy (boundary 3)

Committed and pushed before any measured run. Rules here are fixed; a result
outside a prediction is a finding, never a cue to adjust the protocol.

## Boundary and instrument

- **Boundary 3 (whole-device), measured at the board's DC input** — a DROK
  USB tester inline between the 5 V USB supply and the ROCK 4D's USB-C power
  port. PSU conversion losses are upstream of the boundary and excluded.
  Boundaries 1–2 remain **NOT measured** (no rail sensing; no device
  timestamps).
- Rail as negotiated with the meter inline: **4.94 V** at 0.60–0.61 A idle
  (~3.0 W). 5 V-class rail; no PD step-up.
- The meter is **read by eye by the operator** at marked moments. Its
  accumulated energy counter (Wh) is the measurement; instantaneous V/A/W are
  sanity checks only. Meter self-consumption and accumulator resolution are
  not independently characterized; resolution is taken as one unit in the
  meter's last displayed Wh digit (recorded with the first read).
- **Clock domains:** the meter's internal integrator; the board's
  `CLOCK_MONOTONIC` (run windows); operator wall time at the read marks.
  Synchronization is "operator reads at the orchestrator's mark," with
  uncertainty bounded by read slop, taken as **±10 s per boundary read**. On
  30-minute windows that is ±0.56% of the window per read; combined with
  accumulator quantization this dominates the error budget and is propagated
  into every reported figure.

## Device under test (fixed for all runs)

ROCK 4D (RK3576) at main, board copy ~/rk3576-harness, Debian 12 KDE image,
Wi-Fi connected (AIC 8800D80), desktop session running. Attached USB:
optical mouse, Synaptics touchpad module, IBM USB keyboard, reSpeaker XVF3800
(idle unless stated). Wi-Fi power save off; idle suspend disabled. The
peripheral set is part of the whole-device boundary and stays identical
across runs. CPU governor is `ondemand` (unchangeable without sudo);
frequency snapshots are recorded as provenance, not controlled.

## Runs (in this order; each 30 min by board monotonic clock)

| Run | Condition | Procedure |
|---|---|---|
| E1 | Idle baseline | No pipeline processes; user audio daemons active (boot default); board otherwise untouched |
| E2 | Continuous listening | Stage 4b live pipeline, microphone source (`scripts/kws_stage4b_board.sh`-equivalent live_eval run, ALSA hw:1,0, A72-pinned, daemons stopped per Stage 4b protocol), quiet room |
| E3 | Idle, daemons stopped | As E1 but with user PipeWire/WirePlumber stopped, to attribute E2−E1 between the pipeline and the daemon difference |

Read protocol per run: operator resets (or reads) the accumulator at the
start mark, reports start Wh; reports end Wh at the end mark; reports one
mid-run V/A spot reading. Start/end marks are issued by the orchestrator and
the board logs `CLOCK_MONOTONIC` + UTC at each mark.

## Reported quantities and decision rules

- **Directly measured:** ΔWh per run, each labeled
  "boundary 3, whole-device at board DC input".
- **Derived (labeled as such):** average power per condition (ΔWh / window);
  energy per hour of continuous listening (E2 scaled); **energy per 40 ms
  inference window = E2 average power × 0.040 s** — derived from average
  power, NOT a per-inference measurement; pipeline increment = E2 − E3
  (and E3 − E1 attributed to the audio daemons), each with propagated read
  uncertainty.
- A difference smaller than its propagated uncertainty is reported as
  **not resolved**, never as a measured increment.
- No boundary-1/2 figure, estimate, or proxy is reported.

## Pre-registered predictions (findings either way)

- P1: E1 average power in 2.5–3.5 W (from the spot readings).
- P2: E2 exceeds E3 by at least 0.1 W (pipeline visible at the whole-device
  boundary). If the increment is below the error budget, Stage 5 reports
  "not resolvable with this instrument" — a valid outcome.
- P3: rail voltage stays ≥ 4.75 V at every spot read during E2.
