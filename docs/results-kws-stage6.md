# MLPerf Tiny KWS — Stage 6: duty cycling by burst evaluation (issue #3)

Pre-registered in `docs/preregistration-kws-stage6.md` (commit 1404e62,
pushed before any measured run). The board ran unattended on 2026-10-26
from 00:31:06Z to 03:02:46Z:
- 12 arm runs: six conditions × two passes, 600 s each, in the registered
  seeded order;
- an offline recompute of every pipeline run;
- sub-experiment W twice.

Every run recorded `git_commit` 1404e62 with a clean tracked tree.

**Energy is NOT measured in Stage 6, at any boundary.** Every figure below is
either an OS-reported counter (idle states, frequency residency, runtime PM,
interrupts, context switches) or a latency. None is power.

## Headline

Batching the pipeline's work changes **how often** the cores and the NPU
wake. It does not change **how much** they work or **how deeply** they idle.
The cost is latency, delivered exactly as modelled. Decisions are unaffected,
bit for bit.

| Arm | Batching | Median L_sd (p1 / p2) | A72 busy share | A72 cpu-sleep share | A72 idle entries/s | Interrupts/s | NPU active share |
|---|---|---|---|---|---|---|---|
| I0 | no pipeline | — | 0.0091 / 0.0089 | 0.9888 / 0.9899 | 191 / 157 | 384 / 376 | 0.000 / 0.000 |
| A0 | none (20 ms period) | 4.0 / 4.0 ms | 0.0463 / 0.0460 | 0.9501 / 0.9508 | 461 / 409 | 893 / 893 | 0.993 / 0.994 |
| B200 | compute burst 200 ms | 125.7 / 126.7 ms | 0.0450 / 0.0466 | 0.9523 / 0.9496 | 287 / 279 | 710 / 707 | 0.985 / 0.990 |
| C200 | ALSA period 200 ms | 94.6 / 94.5 ms | 0.0438 / 0.0432 | 0.9525 / 0.9542 | 265 / 216 | 597 / 567 | 0.988 / 0.990 |
| B1000 | compute burst 1 s | 598.3 / 593.4 ms | 0.0450 / 0.0464 | 0.9504 / 0.9487 | 247 / 287 | 656 / 692 | 0.937 / 0.915 |
| C1000 | ALSA period 1 s | 578.5 / 578.9 ms | 0.0441 / 0.0448 | 0.9515 / 0.9501 | 176 / 213 | 535 / 547 | 0.915 / 0.942 |

Shares are fractions of each ~600 s interval: cluster means over CPUs 4–7 for
busy and `cpu-sleep`, and the cluster sum for entries. L_sd is
sample-to-decision latency: from the capture instant of a window's last
sample to the detector's decision.

**Predictions:**
- **P1–P8: all PASS** in both passes.
- **W2: PASS.**
- **W1: FAIL**, in invocation w1. The NPU's runtime suspend turned out not to
  be a pure function of the idle gap; see below.

## Predictions

| | Rule (pre-registered) | Pass 1 | Pass 2 | Result |
|---|---|---|---|---|
| P1 | Every pipeline run loss-free and configured as registered; recompute bit-identical, decisions identical | 5/5 arms | 5/5 arms | **PASS** |
| P2 | Median L_sd within its interval (A0 [0, 20]; B200/C200 [60, 170]; B1000/C1000 [460, 770] ms) | 5/5 | 5/5 | **PASS** |
| P3 | Evaluator main-thread voluntary context switches ≤ 0.6 × A0's (A0: 76.4/s) | 0.36–0.41 | 0.36–0.41 | **PASS** |
| P4 | Busiest DMA interrupt line fires capture samples / period times (±1% + 3) | exact in all arms | exact in all arms | **PASS** |
| P5 | A72 busy share within ±0.01 of A0's | max \|Δ\| 0.0025 | max \|Δ\| 0.0028 | **PASS** |
| P6 | A72 `cpu-sleep` share within ±0.01 of A0's | max \|Δ\| 0.0024 | max \|Δ\| 0.0034 | **PASS** |
| P7 | A72 idle entries: C1000 ≤ 0.6 × A0, B1000 < A0 | C1000 0.38×, B1000 0.54× | C1000 0.52×, B1000 0.70× | **PASS** |
| P8 | NPU active share ≥ 0.95 in A0; B1000 and C1000 ≤ A0 − 0.05 | 0.993; 0.937, 0.915 | 0.994; 0.915, 0.942 | **PASS** |
| W1 | Suspended-before fraction non-decreasing with gap, 0 at gap 0, 1 at 5000 ms | — | — | **FAIL** (w1 not monotone; w2 holds) |
| W2 | Median call time longer when the NPU was suspended than when active | — | — | **PASS** (both invocations) |

**Notes:**
- **P4 counts:** 30,000 (A0/B arms), 3,000 (C200) and 600 (C1000), each
  exactly 9,600,000 captured samples / period.
- **P8 margin:** pass 2's C1000 (0.942) cleared its threshold
  (A0 − 0.05 = 0.944) by only 0.002.

## Integrity and invariance (P1)

- **Configuration and loss:** all ten pipeline runs captured
  9,600,000 samples (30,000 frames) with zero adapter gap samples, overrun
  recoveries, queue overflows or discontinuities. Each ran with its
  registered ALSA period (negotiated exactly) and burst setting. Burst runs
  had a 1 MiB pipe.
- **Windows:** every run evaluated all 14,976 windows, and every window had
  a non-zero peak, so all of them went through MFCC and inference.
- **Recompute:** the offline recompute from each run's saved audio
  reproduced all 14,976 windows' logits bit for bit, the detector states,
  and the decisions.
- **What this proves:** no window fired in the quiet room, so decision
  equality is trivial. The substantive check is the logits: 149,760 windows
  across the ten runs. The two knobs moved only *when* windows were
  evaluated.
- **Mixer and daemons:** the mixer guard ran 923 checks across the whole
  run and changed no control. The user audio units stayed stopped (held by
  keeper sessions) until the run ended.

## Latency (P2)

| Arm | L_sd median | L_sd p99 | L_sd max | L_ad median |
|---|---|---|---|---|
| A0 | 4.0 / 4.0 ms | 13.6 / 13.5 | 103.0 / 99.4 | 3.9 / 3.9 |
| B200 | 125.7 / 126.7 | 199.8 / 203.7 | 208.1 / 221.8 | 125.6 / 126.6 |
| C200 | 94.6 / 94.5 | 174.3 / 174.6 | 305.4 / 179.4 | 14.5 / 14.5 |
| B1000 | 598.3 / 593.4 | 997.8 / 1001.0 | 1018.1 / 1016.8 | 598.2 / 593.3 |
| C1000 | 578.5 / 578.9 | 975.4 / 975.4 | 981.5 / 994.1 | 79.8 / 80.5 |

**How the two batching modes differ:**
- **C arms:** a long ALSA period hides its wait *before* acquisition. L_ad,
  which starts when the capture thread holds the block, sees only the
  queueing behind the period's batch: 14.5 ms (C200) and 80 ms (C1000).
  L_sd, which starts at the sample's capture instant from the driver's
  (position, timestamp) pair, sees the whole wait. Without L_sd the C arms
  would look 80–500 ms faster than they are.
- **B arms:** the wait happens after acquisition, so L_ad and L_sd agree.

**Fit to the model:** the medians sit where the batching model puts them.
- **C arms:** the period is phase-locked to the window grid, so the median
  DMA wait is I/2 − 20 ms (80 ms and 480 ms), plus queueing.
- **B arms:** the drain grid runs on CLOCK_MONOTONIC, so the median is
  I/2 − 20 ms + φ, plus queueing.
- **Pass agreement:** both passes agree to within 5 ms in every arm.
- **Worst cases:** B1000 just exceeds one burst (1.02 s). C200 pass 1 had
  one 305 ms window: a single stall, with p99 at 174 ms.

## Residency (P5–P8)

**Busy and `cpu-sleep` shares do not move (P5, P6).**
- **Busy share:** across the five pipeline arms, the A72 busy share stays
  within 0.0432–0.0466 and the `cpu-sleep` share within 0.9487–0.9542.
  Against the idle reference (busy 0.009, `cpu-sleep` 0.989), the pipeline
  costs about 0.036 of the cluster's time in every arm. That is the work
  itself (median 3.47–3.66 ms per window, 25 windows per second), and
  batching does not change it.
- **`cpu-sleep` share:** WFI shares are negligible. The cores already spent
  the gaps between A0's hops in `cpu-sleep`, the deepest state this kernel
  exposes (370 µs exit latency, 900 µs target residency), so there was no
  deeper idle for batching to reach.

**Wakeups fall; C1000 removes nearly all of the pipeline's share (P3, P7).**
- **Idle-state entries:** A72 entries per second above the same pass's idle
  reference (191 in pass 1, 157 in pass 2) are:
  - A0: +270 / +252
  - B200: +96 / +122
  - B1000: +56 / +130
  - C200: +74 / +59
  - C1000: −15 / +56
- **Interrupts:** total interrupts per second fall from 893 (A0) to
  535–547 (C1000), against 376–384 idle.
- **Evaluator wakeups:** the evaluator's own wakeups fall from 76.4/s to
  27.4/s in the 1 s arms. The remainder is the floor of one blocking NPU
  wait per inference (25/s) plus the drains.
- **Why C beats B:** compute bursts (B) remove only the evaluator's frame
  reads. The capture thread and edge-audio's consumer still wake every
  20 ms, and the SAI DMA still interrupts 50 times per second (P4). Long
  periods (C) remove all of them.

**The NPU suspends between long batches (P8).**
- **A0 and the 200 ms arms:** the NPU's runtime PM active share is
  0.985–0.994. It is not literally 1.0 even at 40 ms hops; see W below.
- **The 1 s arms:** the active share falls to 0.915–0.942.
- **Idle reference:** the NPU was suspended for all of I0.

**Frequency residency (descriptive).**
- **Governor drop:** with `ondemand` uncontrolled, the A72 spent 26–27% of
  the interval at its lowest frequency (408 MHz) in the 1 s arms, against
  6–9% in A0 and the 200 ms arms. Long idle stretches let the governor drop.
- **Compute is not slower:** per-window compute medians were slightly
  *lower* in the 1 s arms (3.47–3.50 ms vs 3.56–3.66 ms in A0 and the 200 ms
  arms). Inside a burst the windows run back to back after the governor has
  ramped.
- **DDR:** the DDR controller stayed at 1320 MHz for ≥ 99% of every
  interval.

## Sub-experiment W: NPU wake-up (W1 FAIL, W2 PASS)

The table gives calls that found the NPU suspended, out of 50 per gap, and
the median call time.

| Gap (ms) | 0 | 10 | 20 | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|---|---|---|---|---|
| w1 suspended | 0 | 1 | 2 | 0 | 1 | 1 | 1 | 4 | 14 | 50 |
| w2 suspended | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 19 | 50 |
| w1 median call (µs) | 3560 | 3682 | 3627 | 3650 | 3707 | 3686 | 3718 | 3735 | 3804 | 6708 |
| w2 median call (µs) | 3559 | 3650 | 3575 | 3683 | 3659 | 3653 | 3701 | 3752 | 3805 | 6744 |

**W1 failed on its pre-registered rule.**
- **What happened:** in w1 the NPU was found suspended in 6 of 300 calls at
  gaps of 10–500 ms. The observed fraction rises at 20 ms (2/50), then
  falls at 50 ms (0/50).
- **What it means:** the premise behind W1 was a clean gap threshold below
  which the NPU never suspends. That premise is wrong. The NPU occasionally
  suspends at short gaps (0–4% of calls), more often at 1 s (6–8%) and 2 s
  (28–38%), and always at 5 s.
- **Consistent evidence:** A0's active share of 0.993, rather than 1.0, at
  40 ms hops.
- **Not established:** the mechanism. It could be a power-off timer not
  re-armed by every job, or a race between the timer and job submission.
- **One anomaly:** in w1 a single call (gap 500 ms) found the NPU active
  but left it suspended, with a 1.25 ms call.

**W2 held in both invocations.**
- **Pooled over gaps:** calls that found the NPU suspended took 6.70 and
  6.73 ms at the median; calls that found it active took 3.68 and 3.66 ms.
  That is a resume cost of about +3 ms per call.
- **Within the same gap,** which holds the preceding sleep and CPU state
  similar, the gap persists:
  - 1000 ms: 6.72 vs 3.72 ms (w1), 6.67 vs 3.75 ms (w2)
  - 2000 ms: 6.63 vs 3.77 ms (w1), 6.69 vs 3.73 ms (w2)

**W's absolute call times are not Stage 3's.** W sleeps between calls, so
`ondemand` had the A72 at 408 MHz before 84–85% of calls. The median call
is therefore about 3.6 ms, against 1.28–1.43 ms in the live runs, where
calls arrive every 40 ms or in bursts. Call time here is synchronous call
wall time, not NPU execution time.

## Deviations and disclosures

- **Before the pre-registration:** a capability probe and a 20 s smoke were
  run (both disclosed in the pre-registration). The residency predictions
  P5–P7 replaced a planned "batching raises `cpu-sleep` share" prediction
  after the smoke, and the P2 lower bound for B arms was corrected. All
  measured outcomes are within the pre-registered rules.
- **Board checkout:** before the runs, ten pre-existing untracked files in
  the board's checkout were moved to `~/board_untracked_aside/`:
  - macOS `._*` leftovers from an earlier tar;
  - `stage1_board.sh`.

  This lets every run record a clean tree. The checkout was synced to
  1404e62 by git bundle.
- **Guard restart:** the mixer guard was restarted from the committed script
  before the run (the smoke had used an uncommitted copy). Its ADC check
  then read RMS 5.26 LSB; the earlier check, quoted in the pre-registration,
  read 4.80. Both are non-zero microphone signals in the quiet room.
- **Keeper sessions:** two keeper ssh sessions overlapped, the second added
  before the run started to outlast the first. Nobody connected during the
  measured windows: one ssh status check came after the run ended.
- **No measured run failed; nothing was re-run.**

## Coverage — NOT measured

- **Energy and power at boundaries 1, 2 and 3: NOT measured.** No residency
  figure here is converted to watts or joules. Whether fewer wakeups save
  measurable whole-device energy needs a better instrument: Stage 5's
  resolves ±0.12 W, and the pipeline's whole increment is 0.30 W.
- **NPU execution time on the device: NOT measured.** `inference_us` is call
  wall time.
- Per-core attribution: not claimed (cluster aggregates only).
- Thermal state: NOT measured. Governors: uncontrolled, recorded per run.
- Detection accuracy: not re-measured. With the same windows and
  bit-identical logits, Stage 4's ledger carries over unchanged.
- The mechanism of the NPU's occasional short-gap suspends: NOT established.

## Provenance

- **Code:** branch `feature/kws-stage6-duty-cycling` at 1404e62 on the board,
  tracked tree clean for every run and W invocation.
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`, one boot.
  - Governor: `ondemand` on both policies.
  - CPUs: pipeline and capture pinned to 4–7.
  - Audio: ES8388 at card 2 (resolved by name); user audio units stopped;
    greeter PipeWire pair running.
- **Model and runtime:** `artifacts/kws_logits_rk3576.rknn`, SHA256
  `d8f1bd2e…f2249`. librknnrt 2.3.2, `/usr/lib/librknnrt.so`, SHA256
  `d31fc19c…738e8`.
- **Capture and detector:** `ea_capture` binary `4efda832…4670`, built from
  source `98e0b638…6b49`. Frozen Stage 4 parameters `2c277491…eedac`.
- **Evidence:** gitignored, on the board and pulled to the host, without the
  saved audio.
  - `results_board_kws_stage6_runs/`: per run `live_run.json` (with its
    residency snapshots and delta), `frames.jsonl`, `windows.jsonl`,
    `events.jsonl`, `capture_meta.json` and `recompute.json`; plus
    `schedule.txt`, `w1/` and `w2/`.
  - `results_board_kws_stage6/`: progress log, mixer guard log, mixer and
    daemon snapshots, ADC checks, ALSA probe, smoke.
  - The saved audio (`capture.wav`, about 19 MB per run) stays on the
    board.
- **Analysis:** `scripts/kws_stage6_analyze.py` (stdlib), report in the
  gitignored `results_board_kws_stage6/report.json`.
