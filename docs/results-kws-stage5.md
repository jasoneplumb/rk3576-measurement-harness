# MLPerf Tiny KWS — Stage 5: whole-device energy, boundary 3 (issue #3)

Pre-registered in `docs/preregistration-kws-stage5.md` (committed 414455d
before any run; Addendum 1 committed dc34f3b before any measured window).
Three 30-minute windows at the board's DC input, bracketed by operator reads
of an inline DROK USB tester, run in order E1 (idle, boot default) →
E2 (continuous listening) → E3 (idle, user audio units stopped), all on one
boot of the board on 2026-10-22.

**Headline (boundary 3, whole-device at the board DC input; energy figures
DERIVED per Addendum 1):**

| Quantity | Value | Label |
|---|---|---|
| E1 idle (boot default) | 2.978 ± 0.048 W | derived average power |
| E2 continuous listening | 3.270 ± 0.064 W | derived average power |
| E3 idle, user audio units stopped | 2.965 ± 0.052 W | derived average power |
| Pipeline increment E2 − E3 | **+0.305 ± 0.116 W** | derived; resolved |
| Daemon increment E3 − E1 | −0.013 ± 0.100 W | **not resolved** |
| Energy per hour of continuous listening | 3.27 ± 0.06 Wh/h | derived (E2 scaled) |
| Energy per 40 ms inference window | 130.8 ± 2.6 mJ | derived from average power, **not** a per-inference measurement |

Predictions: **P1 PASS** (E1 spot powers 2.94/3.03/2.99 W and derived
2.98 W, all inside 2.5–3.5 W), **P2 PASS** (E2 − E3 = 0.305 W ≥ 0.1 W,
resolved above the error budget), **P3 PASS** (E2 spot rail 4.86/4.87/4.82 V,
all ≥ 4.75 V).

## Instrument: what the meter actually exposes (Addendum 1)

The pre-registration assumed a Wh accumulator. The meter's operator-cycled
fields are V, A, P (instantaneous W), and a cumulative capacity register C
displayed `X.XXX` Ah (last digit 1 mAh); no Wh field was found. Before any
measured window, Addendum 1 (dc34f3b) switched the direct measurand to
**ΔAh between board-logged marks** and made energy a derived quantity,
ΔAh × V̄ (mean of the run's spot-V reads).

The register was identified by a timed calibration before any window: over a
marked 893.70 s idle interval C advanced 9.259 → 9.411 Ah (152 mAh ⇒
0.612 A), matching the concurrent spot current 0.61 A; every prior operator
read is consistent with the same register (the operator reports the trailing
three digits; leading digits are reconstructed and verified against current ×
time). A first E1 attempt (18:40–19:10Z) is **void**: its boundary reads were
this register misidentified as Wh. It was discarded before the addendum, not
used.

## Protocol as executed

- Marks: `scripts/kws_stage5_board.sh mark <label>` logs UTC,
  `CLOCK_MONOTONIC`, cpufreq per policy, and devfreq (NPU/GPU/VOP/DMC) on the
  board at each boundary; the operator reads the meter at the orchestrator's
  prompt and the mark is logged on their reply (pre-registered slop
  ±10 s/read).
- E2 pipeline: Stage 4b-equivalent live run (`scripts/live_eval.py --cpus 4-7
  --mode run --backend rknn --model artifacts/kws_logits_rk3576.rknn --source
  alsa`, ES8388 capture, registered mixer + 10 s mixer guard, user audio
  units stopped, ADC non-zero check before start), launched detached for
  2100 s so it brackets the 1800 s window: the window starts only after the
  first captured frame and the pipeline was verified alive at the end mark.
- Windows are defined mark-to-mark on the board clock and ran slightly over
  the 30-minute nominal because end marks await the operator's reply
  (E1 2003.3 s, E2 2061.2 s, E3 1873.5 s). Durations enter the arithmetic
  directly, so this stretches the windows; it does not bias them.

### Marks

| Label | UTC | monotonic (s) |
|---|---|---|
| e1b_start | 2026-10-22T20:03:50.097Z | 57223.317 |
| e1b_mid | 20:19:00.909Z | 58134.129 |
| e1b_end | 20:37:13.434Z | 59226.654 |
| e2_start | 20:42:19.413Z | 59532.633 |
| e2_mid | 20:57:35.706Z | 60448.926 |
| e2_end | 21:16:40.651Z | 61593.871 |
| e3_start | 21:17:41.776Z | 61654.996 |
| e3_mid | 21:32:51.919Z | 62565.139 |
| e3_end | 21:48:55.295Z | 63528.515 |

Void/calibration marks (first E1 attempt, register calibration) are in the
board's `results_board_kws_stage5/marks.jsonl` and
`docs/kws_stage5/reads.json`.

## Measured and derived quantities

Direct measurement per run — **ΔAh, boundary 3, whole-device charge at the
board DC input** (accumulator resolution 1 mAh):

| Run | C start → end (Ah) | ΔAh (mAh) | window (s) | avg current (A) | spots V, A |
|---|---|---|---|---|---|
| E1 | 9.483 → 9.816 | 333 | 2003.34 | 0.598 | 4.98/0.60, 4.97/0.61, 4.98/0.60 |
| E2 | 9.868 → 10.254 | 386 | 2061.24 | 0.674 | 4.86/0.71, 4.87/0.75, 4.82/0.71 |
| E3 | 10.265 → 10.582 | 317 | 1873.52 | 0.609 | 4.86/0.61, —, 4.876/0.61 |

Derived energy and power (Addendum 1: E = ΔAh × V̄; worst-case linear
uncertainty = 1 mAh/ΔmAh + 20 s/window + u_V/V̄, where u_V = half the run's
spot-V range + 0.01 V):

| Run | V̄ (V) | energy (Wh, derived) | avg power (W, derived) | rel. uncertainty |
|---|---|---|---|---|
| E1 | 4.977 | 1.657 ± 0.027 | 2.978 ± 0.048 | 1.60% (0.30% quant + 1.00% slop + 0.30% V) |
| E2 | 4.850 | 1.872 ± 0.037 | 3.270 ± 0.064 | 1.95% (0.26% + 0.97% + 0.72%) |
| E3 | 4.868 | 1.543 ± 0.027 | 2.965 ± 0.052 | 1.75% (0.32% + 1.07% + 0.37%) |

Increments (uncertainties added worst-case):

- **E2 − E3 (the pipeline, decisive): +0.305 ± 0.116 W — resolved.**
  Continuous listening costs ~10% of whole-device idle power, or
  ~0.31 Wh per hour of listening beyond daemons-stopped idle.
- E3 − E1 (the audio-daemon difference): −0.013 ± 0.100 W — **not
  resolved**, and expectedly so (see findings: at boot default no user
  session exists, so the "active" user daemons of E1 were not actually
  running between marks).
- E2 − E1: +0.292 ± 0.111 W — resolved (secondary; same story as E2 − E3).

Analysis: `scripts/kws_stage5_analyze.py` (stdlib only) over
`docs/kws_stage5/reads.json`; report JSON in the gitignored
`results_board_kws_stage5/report.json`.

## E2 run evidence

105 000 frames (2100.0 s, zero loss), 52 476 inference windows, **0
detection events** in the quiet room (detections would have been incidental;
there were none). Pipeline monotonic span 59505.0–61605.0 s fully brackets
the energy window 59532.6–61593.9 s, and it was verified alive at the end
mark. Mixer guard: no control changed. ADC check before start: non-zero
microphone signal (RMS 4.49 LSB). Evidence (gitignored, board-side):
`results_board_kws_stage5_e2/` — `live_run.json`, `frames.jsonl`,
`windows.jsonl`, `capture.wav`, mixer snapshots before/after both cards,
`mixer_guard.log`, `adc_check.json`.

## Findings

1. **The instrument has no Wh register** (Addendum 1). Energy at boundary 3
   is reportable only as a derived quantity on this hardware; the charge
   accumulator (1 mAh) is good: quantization is the *smallest* term in the
   budget, read slop the largest.
2. **E2 spot currents all exceed the window average** (0.71–0.75 A spots vs
   0.674 A from ΔAh; E1/E3 spots match their averages). Consistent with a
   bursty load caught at elevated moments — each spot read coincides with an
   orchestrator ssh mark, itself a perturbation — or uncharacterized
   integrator/display behavior. Per the pre-registration, instantaneous
   reads are sanity checks only; they enter the result only through V̄ (the
   budget's u_V covers the spread) and P3.
3. **radxa has no login session at boot default**: the board sits at the
   greeter, and each ssh login starts a fresh `systemd --user` manager that
   starts the audio units via `default.target` and tears everything down
   when the last session ends (journal evidence, managers pid 3053 → 3115).
   Consequences: (a) E1's "user audio daemons active" held only for seconds
   around each mark — E1 is honestly "boot-default idle, greeter PipeWire
   pair only"; (b) a stopped unit does not stay stopped across ssh sessions,
   so E2/E3 held one persistent "keeper" ssh session open for the whole
   span (an idle `sleep`; present in E2 and E3, absent in E1); (c) the
   greeter's Debian-gdm PipeWire pair ran in all three runs (unstoppable
   without sudo, as in Stage 4b). The null E3 − E1 is the measurable
   confirmation.
4. **Sound-card indices are enumeration-order and changed this boot** (the
   reSpeaker USB array took card 0, moving ES8388 from hw:1,0 to hw:2,0).
   `scripts/kws_stage5_board.sh` resolves cards by name from
   `/proc/asound/cards`; Stage 4b's script and docs reference hw:1,0 and
   will hit the same issue on such boots.
5. **Protocol deviations, all recorded:** the void first E1 attempt
   (register misidentification, before Addendum 1); windows 4–15% over the
   30-minute nominal (operator-reply latency at end marks; no bias); E3's
   mid-run V/A spot read was not reported (E3's V̄ uses start and end spots);
   the E2 start V/A spot was read ~2 min after the start mark.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured** (no rail sensing, no
  device-side execution timestamps).
- **Boundary 2 (subsystem energy): NOT measured** (no per-rail sensing).
- Per-inference energy: NOT measured — the 130.8 mJ/40 ms figure is E2
  average power × 0.040 s, nothing finer.
- Instrument absolute calibration: NOT characterized. A consumer meter read
  by eye; the stated uncertainties cover read slop, quantization, and
  spot-V spread only, not instrument bias. Within-session increments are
  unaffected to first order.
- Meter self-consumption: NOT characterized (inline, downstream of the
  supply; part of the boundary as wired).
- PSU conversion losses: excluded by the boundary definition (upstream of
  the meter).
- Duty cycling / power states: Stage 6.

## Provenance

- Repository: branch `feature/kws-stage5-energy`; protocol scripts at
  e974c71 on the board (board working copy dirty only by pre-existing
  untracked `._*` files and an uncommitted `docs/kws_stage5/reads.json`
  sync artifact; tracked scripts identical to the commit).
- Board: Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  6.1.84-13-rk2410-nocsf, one boot for all runs; governor `ondemand`
  (unchangeable without sudo). Frequency snapshots at every mark: CPU
  policies read 2016 MHz (A53) / 2208 MHz (A72) at mark instants (the mark
  ssh itself raises them — snapshots are provenance, not controlled
  conditions), NPU 950 MHz, GPU 300 MHz, DMC 1320/2736 MHz varying.
- Model: `artifacts/kws_logits_rk3576.rknn`, SHA256
  `d8f1bd2ea97822fd1d607ccbaef220150bc826a740fbc4ca3111189a2b3f2249`;
  runtime librknnrt 2.3.2 (429f97ae6b), driver 0.9.8,
  rknn-toolkit-lite2 2.3.2, numpy 1.26.4.
- Instrument and reads: `docs/kws_stage5/reads.json` (operator reads, marks,
  register calibration, void attempt); board marks in
  `results_board_kws_stage5/marks.jsonl` (gitignored).
- Peripheral set fixed across runs: Wi-Fi (power save off), optical mouse,
  Synaptics touchpad module, IBM USB keyboard, reSpeaker XVF3800 (idle).
  Rail negotiated ~4.9 V throughout (spot range 4.82–4.98 V).
