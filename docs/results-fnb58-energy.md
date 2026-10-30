# Whole-device energy via FNB58 automated logging — 2026-10-30 (issue #56)

Pre-registered in `docs/preregistration-fnb58-energy.md` (commit f78010c,
merged before any measured window). Three windows ran in the registered order
E1 (idle, boot default) → E2 (continuous listening) → E3 (idle, user audio
units stopped) on one boot of the board (2026-10-30 16:34:34 UTC), inside a
single continuous 6092 s FNB58 capture logged at 100 samples/s on the bench
host. All three windows are **valid as registered** and all five predictions
**PASS**.

Power figures are **boundary 3, whole-device at the board DC input as wired;
host-integrated from FNB58 samples**. Energy is mean power × window length;
gaps enter the budget and are never filled with data. Boundaries 1 and 2
(inference-only and per-subsystem energy) are NOT measured, and no figure here
is a per-inference measurement.

## Headline

**Automated 100 Hz logging reproduces every resolved Stage 5 result and
shrinks the error budget by about 100×.** The registered closing rules all
hold: `question_answered: true`, `method_adopted: true`,
`instrument_consistent: true`.

| Quantity | FNB58 (this run) | Stage 5 (DROK, by eye) | Agreement |
|---|---|---|---|
| E1 idle (boot default) | **3.0031 ± 0.0005 W** | 2.978 ± 0.048 W | +0.025 W, inside Stage 5's budget |
| E2 continuous listening | **3.2852 ± 0.0006 W** | 3.270 ± 0.064 W | +0.015 W, inside |
| E3 idle, user audio units stopped | **2.9712 ± 0.0005 W** | 2.965 ± 0.052 W | +0.006 W, inside |
| Pipeline increment E2 − E3 | **+0.3140 ± 0.0011 W**, resolved | +0.304 ± 0.116 W, resolved | +0.010 W, inside |
| Daemon/session increment E3 − E1 | **−0.0319 ± 0.0010 W**, resolved | −0.013 ± 0.100 W, **not resolved** | same sign; now resolved |
| Secondary E2 − E1 | +0.2821 ± 0.0010 W, resolved | +0.292 ± 0.111 W, resolved | inside |
| Relative uncertainty per window | **0.0150 – 0.0177 %** | 1.60 – 1.95 % | ~100× smaller |

Derived from E2, labels unchanged from Stage 5: **3.2852 ± 0.0006 Wh per hour
of continuous listening**, and **131.41 ± 0.02 mJ per 40 ms inference window**
— the latter is E2 average power × 0.040 s, **not** a per-inference
measurement.

## Predictions

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| P1 | 2.5 W ≤ mean power(E1) ≤ 3.5 W | 3.0031 W | **PASS** |
| P2 | E2 − E3 ≥ 0.1 W and larger than its combined uncertainty | +0.3140 W vs u 0.0011 W (290× its budget) | **PASS** |
| P3 | ≥ 99 % of E2's samples read ≥ 4.75 V | 100.000 % (180 400/180 400); E2 v_min 5.00437 V | **PASS** |
| P4 | \|mean power(E1) − 2.978 W\| ≤ 0.30 W | \|3.0031 − 2.978\| = 0.0251 W | **PASS** |
| P5 | every window: coverage ≥ 99 %, CRC-bad ≤ 0.1 % | coverage 99.9986 / 99.9983 / 99.9981 %; 0 CRC-bad packets in 152 309 | **PASS** |

Registered interpretation, applied: **#56 is answered** (three valid windows,
P1–P5 all resolve). **`method_adopted`** holds — automated FNB58 logging
replaces operator-read ΔAh for boundary-3 work from here on.
**`instrument_consistent`** holds (P4 PASS), so this is not the
cross-instrument discrepancy the pre-registration allowed for.

## Windows as executed

Marks are `scripts/kws_stage5_board.sh mark <label>` on the board clock;
`scripts/host_board_clock_offset.py` probed board−host before and after every
window (both probes required, n = 2 each). Monotonic clocks rise continuously
from 9603 s to 15645 s across all marks — one boot, no reset.

| Window | Start mark (UTC) | End mark (UTC) | Length | Offset (median) | u_offset | Spread |
|---|---|---|---|---|---|---|
| E1 | 19:14:37.397Z | 19:47:58.674Z | 2001.28 s | +0.1354 s | 0.1363 s | 0.0274 s |
| E2 | 19:49:39.446Z | 20:19:43.374Z | 1803.93 s | +0.1354 s | 0.1371 s | 0.0352 s |
| E3 | 20:25:16.150Z | 20:55:19.371Z | 1803.22 s | +0.1568 s | 0.1417 s | 0.0349 s |

Every window satisfied all eight registered validity checks: marks present,
logger stop record present, length within [1750, 2100] s, coverage ≥ 99 %,
CRC-bad ≤ 0.1 %, both offset probes present with uncertainty ≤ 0.5 s and
spread ≤ 0.5 s.

### Uncertainty budget

The registered budget is `2·u_offset/T + gap fraction + CRC-bad fraction`.
Clock alignment dominates; gaps contribute ~10 %; CRC contributes nothing.

| Window | 2·u_offset/T | gap fraction | CRC-bad fraction | total | absolute |
|---|---|---|---|---|---|
| E1 | 0.013623 % | 0.001403 % | 0 | **0.015026 %** | ± 0.00045 W |
| E2 | 0.015204 % | 0.001739 % | 0 | **0.016943 %** | ± 0.00056 W |
| E3 | 0.015722 % | 0.001936 % | 0 | **0.017657 %** | ± 0.00052 W |

Gap time was 0.028 / 0.031 / 0.035 s out of ~1800–2000 s. This replaces
Stage 5's ±10 s-per-boundary read slop (±1.0–1.1 % alone).

### Energy and samples

| Window | Energy (Wh) | Samples | Packets | CRC-bad | V̄ | V range | Ī | Ī range |
|---|---|---|---|---|---|---|---|---|
| E1 | 1.6695 | 200 136 | 50 034 | 0 | 5.0965 V | 5.0131–5.1144 | 0.58926 A | 0.5219–1.0184 |
| E2 | 1.6462 | 180 400 | 45 100 | 0 | 5.0833 V | 5.0044–5.1081 | 0.64637 A | 0.5416–1.0187 |
| E3 | 1.4883 | 180 340 | 45 085 | 0 | 5.0973 V | 5.0256–5.1131 | 0.58290 A | 0.5144–1.0022 |

E2's Wh is below E1's only because its window is shorter — energy is mean
power × window length, so compare the power column, not the Wh column. Meter
internal temperature stayed within 30.1–30.9 °C across the session.

### Within-window power distribution (descriptive)

Per-packet power (the registered packet statistic), percentiles over each
window. This is what the DROK could not show at all.

| Window | p0 | p5 | p50 | p95 | p99 | p100 | mean |
|---|---|---|---|---|---|---|---|
| E1 | 2.814 W | 2.913 | 3.003 | 3.092 | 3.140 | 4.203 | 3.0031 |
| E2 | 2.966 W | 3.112 | 3.271 | 3.491 | 3.599 | 4.403 | 3.2852 |
| E3 | 2.805 W | 2.884 | 2.971 | 3.058 | 3.098 | 4.324 | 2.9712 |

E2 is visibly bursty: 15.40 % of its samples read ≥ 3.5 W and 3.05 % read
≥ 4.0 W, against 0.034 % and 0.008 % in E1. Computed with a scratch
descriptive script over the same capture; the registered quantities above come
only from `scripts/fnb58_energy_analyze.py`.

## E2 run evidence

The Stage 4b-equivalent live pipeline (`scripts/live_eval.py --cpus 4-7
--mode run --backend rknn --model artifacts/kws_logits_rk3576.rknn --source
alsa --device hw:2,0`) ran detached for 2100 s: **105 000 frames (2100.0 s,
zero loss), 52 476 inference windows, 0 detection events** in a quiet room
(detections would have been incidental; there were none). Its monotonic span
11 696.02–13 796.09 s fully brackets the energy window 11 705.11–13 509.04 s
(9.1 s before the start mark, 287.0 s after the end mark), and
`e2-status` at the end mark reported `pipeline_alive yes frames 90650`.

ES8388 resolved by name from `/proc/asound/cards` to card 2 (the reSpeaker USB
array again took card 0, as in Stage 5). Registered mixer applied and held:
the 10 s mixer guard ran 211 checks with **0 reasserts**. ADC non-zero check
before start: RMS 5.28 LSB, peak 19, non-zero fraction 0.955. User audio units
were stopped and held stopped by the keeper ssh session for the whole of E2
and E3 (`check-idle e3` → `IDLE_OK e3` immediately before E3's start mark),
and restored afterwards.

Board-side evidence (gitignored): `results_board_kws_stage5_e2/` —
`live_run.json`, `frames.jsonl`, `windows.jsonl`, `capture.wav`,
`capture_meta.json`, mixer snapshots before/after both cards,
`mixer_guard.log`, `adc_check.json`.

## Findings

1. **The method replaces operator reads.** One continuous capture over 6092 s
   produced 152 309 packets / 609 236 samples with **zero CRC-bad packets**
   and ≥ 99.998 % window coverage, no meter wedge, and no board ssh between
   any window's marks. The per-window budget fell from Stage 5's 1.60–1.95 %
   to 0.0150–0.0177 %, and the error term that dominated Stage 5 (operator
   read slop) is gone entirely: what remains is clock alignment, measured, at
   ~0.015 %. `method_adopted` is the registered consequence.

2. **The pipeline increment reproduces exactly.** E2 − E3 = +0.3140 ±
   0.0011 W against Stage 5's +0.304 ± 0.116 W — the new value sits inside the
   old interval, now resolved 290× over its own budget instead of 2.6×.
   Continuous listening still costs ~10.6 % of whole-device idle power, or
   ~0.31 Wh per hour of listening beyond daemons-stopped idle.

3. **E3 − E1 is now resolved, and it is small and negative:** −0.0319 ±
   0.0010 W. Stage 5 measured −0.013 ± 0.100 W and could not resolve it. The
   sign agrees. **This does not attribute 32 mW to the audio daemons:** E1 and
   E3 differ in two ways at once (E3 holds a keeper ssh session *and* has the
   user audio units stopped; E1 is boot default, where per Stage 5 finding 3
   no user session and therefore no user audio units exist between marks).
   The honest reading is that two idle configurations differ by 32 mW, which
   this instrument can now see and the DROK could not.

4. **Cross-instrument consistency holds despite a different rail reading.**
   The FNB58 read V̄ 5.083–5.097 V where the DROK's Stage 5 spot reads were
   4.82–4.98 V — ~2.4 % higher. Power still agrees to 0.025 W on E1 because
   the FNB58's current reads correspondingly lower (0.589 A vs Stage 5's
   ΔAh-derived 0.598 A). The wiring is also not identical: the DROK has been
   removed from the chain for this session (see deviations), so the FNB58 path
   has one less inline meter drop. Neither instrument's absolute calibration
   is characterized, so this is consistency between two uncalibrated
   instruments on slightly different wiring, not a calibration result.

5. **Stage 5's finding 2 is explained.** Stage 5 noted that all three E2 spot
   currents (0.71 / 0.75 / 0.71 A) exceeded its ΔAh window average (0.674 A),
   and offered two candidate explanations: a bursty load caught at elevated
   moments (each spot read coincided with an orchestrator ssh mark, itself a
   perturbation) or uncharacterized integrator behaviour. The FNB58
   distribution supports the first: E2 is genuinely bursty, but only 12.64 %
   of its samples read ≥ 0.71 A and 19.45 % read ≥ 0.674 A. Three independent
   reads all landing in the top ~12.6 % is ~0.2 % likely by chance, which fits
   reads taken at ssh-perturbed moments. The comparison crosses two
   uncalibrated instruments and two boots, so it supports the mechanism
   rather than proving it.

6. **Brief ~1 A spikes exist at idle too.** Every window's maximum sample sits
   at 1.00–1.02 A / 4.20–4.40 W, including both idle windows, but they are
   rare at idle (0.008 % of E1 samples ≥ 4.0 W) and common under the pipeline
   (3.05 % of E2). Their source is NOT identified — nothing here attributes
   them to any subsystem.

## Deviations and disclosures

- **Tooling smoke** (allowed and pre-disclosed; not data). One logged
  interval, 19:11:53.936Z → 19:12:54.279Z, **60.34 s** mark-to-mark
  (`smoke_start`/`smoke_end`), with bracketing offset probes (n = 3), run
  through the analyzer's `window` subcommand. Its only failing integrity check
  was `window_length_ok` — by design, the registered [1750, 2100] s bound
  rejects a 60 s interval; everything else (marks, stop record, coverage
  99.896 %, 0 CRC-bad, offset uncertainty and spread, both probes) passed. Its
  mean power was 3.046 W over a separate capture file. **The smoke forced no
  tooling change, so nothing was committed between it and E1**, and the run
  commit is the pre-registration commit f78010c. The smoke was intended to run
  75 s; the end mark was issued once the registered ≥ 60 s minimum was met and
  before the 75 s timer fired.
- **Analyzer `question_answered` corrected after the measured windows, with no
  effect on any result.** Code review of this document found that
  `scripts/fnb58_energy_analyze.py` derived `question_answered` from window
  validity alone, where the registered rule is "all three windows are valid
  **and** P1–P5 each resolve" — so the field would have read `true` for some
  future run with three valid windows but a FAILED prediction. The one-line
  conformance fix, plus a test that pins the rule, ships in the same pull
  request as this document. It brings the registered *implementation* into
  line with the registered *text*; it does not change the rule. Re-running
  `report` over the three unmodified window files produced a **byte-identical
  report**, because P1–P5 each PASS independently — `question_answered` was
  and is `true` for this run, and every verdict stated above is the registered
  rule evaluated in full.
- **E1's window is 2001.3 s; E2's and E3's are 1803.9 s and 1803.2 s.** All
  three are inside the registered [1750, 2100] s bound and all three exceed
  the registered ≥ 1800 s wait. E1's end mark was issued by hand 201 s after
  its 1800 s wait elapsed. For E2 and E3 the end sequence (sleep → end mark →
  `e2-status` for E2 → offset probe) was issued by a scratch bench-side
  session script rather than by hand, to bound that latency: the registered
  E2 pipeline covers only 2100 s, so a 200 s turnaround would have risked the
  pipeline exiting before the end mark. The script issues exactly the
  registered sequence and changes no registered rule or committed script;
  window length enters the arithmetic directly, so unequal lengths do not bias
  the power figures.
- **The DROK meter is no longer in the inline chain.** The operator-recorded
  chain at the DC input for this session is **supply → FNB58 → board**
  (recorded before E1, as registered). Stage 5's boundary was wired
  supply → DROK → board. The boundary is defined "as wired", so the two
  sessions' boundaries are not wired identically — relevant to finding 4 and
  to P4, which passed anyway.
- **Board housekeeping before E1.** Stage 5's leftover state blocks the
  registered board script, so `results_board_kws_stage5/stopped_units.txt` and
  `results_board_kws_stage5_e2/` were moved aside (to `stopped_units.stage5.txt`
  and `results_board_kws_stage5_e2_stage5archive`) before E1. No script was
  modified. This session's marks are appended to Stage 5's
  `results_board_kws_stage5/marks.jsonl`, which therefore holds both sessions'
  marks plus the smoke's.
- **Mark ssh sessions perturb the window edges, as in Stage 5.** Each mark is
  an ssh login, which starts a fresh `systemd --user` manager that starts the
  user audio units and tears them down when the session ends (Stage 5
  finding 3). So E1 — boot default, with no session held between marks, as
  registered — has a few seconds of user-daemon activity bleeding past its
  start mark and before its end mark. The perturbation is at the edges of a
  ~2000 s window, unchanged from Stage 5.
- **Registered in-window board activity, listed for completeness, not
  deviations:** during E2 the live pipeline and the 10 s mixer guard ran on
  the board, and during E2 and E3 the keeper ssh session was held open (an
  idle `sleep`); the keeper is absent in E1. All three are the registered
  conditions.
- **Nothing else touched the board inside any window.** No ssh ran between any
  window's start and end marks beyond the above; host-side monitoring read
  only local files.
- **No window failed validity and nothing was re-run.** The registered
  one-re-run-per-window exception for instrument/logging failure was not
  used. No meter wedge occurred: the meter enumerated before the session and
  again after it, and presence was only ever checked with `hid.enumerate()`.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured.** **Boundary 2
  (subsystem energy): NOT measured** (no rail sensing).
- Per-inference energy: NOT measured. The 131.41 mJ/40 ms figure is E2
  average power × 0.040 s, nothing finer.
- Instrument absolute calibration: NOT characterized (manufacturer spec
  only). Meter self-consumption: NOT characterized — part of the boundary as
  wired.
- The meter's internal sample clock versus host time: not characterized
  beyond the shared per-packet host timestamps (four samples per packet,
  ~40 ms cadence). No sub-second alignment is claimed.
- PSU conversion losses: excluded by the boundary definition (upstream of the
  meter).
- The source of the ~1 A / 4.2–4.4 W spikes (finding 6): NOT identified.
- Duty-cycled conditions (Stage 6 regimes): not re-measured here.
- Board load average was sampled at three points (0.09 before E1, 0.32 at
  E1's end mark, 0.00 after E3), not at every mark — the mark record carries
  frequencies, not load.

## Provenance

- **Code:** `main` at f78010c (the pre-registration commit) on both host and
  board; board tracked tree clean before and after the session, verified at
  the run commit. Host tracked tree clean (untracked `clones/`,
  `eval_stream.wav`, `logs/` only). Board synced by git bundle over scp.
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12.13,
  kernel `6.1.84-13-rk2410-nocsf`, Python 3.11.2, **one boot for all windows**
  (2026-10-30 16:34:34 UTC; uptime unbroken through the session).
  - Governors: `ondemand` (CPU), `dmc_ondemand` (DDR), `rknpu_ondemand` (NPU),
    `simple_ondemand` (GPU) — untouched; frequency snapshots at marks are
    provenance, not control. At the six marks: policy0 2016 MHz, policy4
    2208 MHz (the mark ssh itself raises them), NPU 950 MHz, GPU 300 MHz, VOP
    702 MHz, DMC 1320 MHz at five marks and 1968 MHz at E1's end mark.
  - Peripheral set fixed across all windows, as Stage 5: Wi-Fi (AIC8800D80,
    the only network link; `end0` down), optical mouse, Synaptics touchpad,
    IBM USB keyboard + UltraNav hub, reSpeaker XVF3800 (idle). Thermal zones
    49.9–54.5 °C before E1.
- **Model and runtime (E2):** `artifacts/kws_logits_rk3576.rknn` SHA256
  `d8f1bd2ea97822fd1d607ccbaef220150bc826a740fbc4ca3111189a2b3f2249`;
  librknnrt 2.3.2 (429f97ae6b) at `/usr/lib/librknnrt.so` SHA256
  `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`, driver
  0.9.8, RKNN-Toolkit-Lite2 2.3.2, numpy 1.26.4. Capture binary
  `artifacts/ea_capture` SHA256 `4efda832…a4670` from edge-audio
  `23b64fff2dbfac08a77179514b8b5a5d349eb5c4`, ALSA 1.2.8.
- **Instrument:** FNIRSI FNB58, VID:PID 2e3c:5558, serial `0ACE09F574F1`,
  inline at the board DC input, data port on the bench host. Operator-recorded
  chain: **supply → FNB58 → board**. 100 samples/s nominal; measured
  609 236 samples over 6092.0 s = 100.0 samples/s; four samples per packet
  share one host `time.time_ns()` timestamp.
- **Bench host:** macOS 26.6.2 (Darwin 25.6.0), `caffeinate -dimsu` held for
  the whole session so logging never paused; logger run under a scratch venv
  (Python 3.15.2, `hidapi==0.15.0`, a bench-only dependency absent from
  `requirements.txt`).
- **Analysis:** `scripts/fnb58_energy_analyze.py` (stdlib only, registered
  constants) run in the pinned container `rkbase:latest`
  (`sha256:ecd5df33c90a6100f1220d223432ee0c8239dd2f8d2ad71b6230ca11835c4a00`,
  linux/amd64, Ubuntu 22.04): three `window` invocations plus `report`. The
  `report` step was run twice — before and after the `question_answered`
  conformance fix disclosed above — with byte-identical output.
- **Evidence (gitignored, on the host):** `results_board_fnb58_energy/` —
  `session_capture.jsonl` (the continuous 6092 s capture, 69 MB),
  `smoke_capture.jsonl`, `marks.jsonl` (pulled from the board),
  `fe{1,2,3}_offsets.json`, `fe{1,2,3}_window.json`, `smoke_window.json`,
  `report.json`, `descriptive_stats.json`, and the pulled E2 run evidence.
