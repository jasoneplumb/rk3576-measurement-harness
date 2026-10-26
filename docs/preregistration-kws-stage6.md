# Pre-registration: Stage 6 — duty cycling by burst evaluation (residency and latency)

Committed and pushed before any measured run. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed run is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, committed addendum.

## Question and scope

Stage 6 of issue #3 (stub 4: duty cycling and power-state transitions) asks
what batching the keyword-spotting pipeline's work does to the board's
**power-state residency** and to **detection latency**, while capture keeps
every sample.

- **Mechanism (decided with the requester, 2026-10-25):** burst processing
  with capture always on. MFCC and inference run in batches instead of once
  per 40 ms hop. The same windows are evaluated on the same samples, so
  decisions cannot change. Only *when* each window is evaluated moves.
- **Two knobs:**
  - **compute burst:** the evaluator drains the capture pipe every T ms on
    CLOCK_MONOTONIC (`live_eval.py --burst-ms`);
  - **ALSA period:** the driver wakes the capture thread once per period
    (`--period`, `--buffer`).
- **Energy is NOT measured in Stage 6, at any boundary** (requester's choice).
  The Stage 5 instrument resolves ±0.12 W on a 30-minute difference, against
  a whole pipeline increment of 0.30 W. Every quantity below is either an
  OS-reported counter or a latency. None is converted to power or energy.

## Device under test (fixed for all runs)

- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12 vendor image,
  kernel `6.1.84-13-rk2410-nocsf`. All runs happen in one boot (booted
  2026-10-26 00:03:39 by `uptime -s`).
- **Peripherals:** Wi-Fi associated, power save off. Attached USB: optical
  mouse, Synaptics touchpad module, IBM USB keyboard, reSpeaker XVF3800
  (idle; it enumerated as card 0 this boot). The ES8388 is card 2, resolved
  by name.
- **Audio daemons:**
  - The user audio units (PipeWire, WirePlumber) are stopped for the whole
    run, held by one keeper ssh session (Stage 5 finding 3).
  - The greeter's Debian-gdm PipeWire pair keeps running; it cannot be
    stopped without sudo.
  - The registered capture mixer (Stage 4b/5, plus loopback off) is applied
    and guarded every 10 s.
  - The ADC non-zero check before the run passed: RMS 4.80 LSB, quiet room.
- **CPU and frequency:**
  - The pipeline and capture processes are pinned to the A72 cluster
    (CPUs 4–7, verified).
  - The CPU governor is `ondemand` on both policies, and NPU, GPU and DDR
    devfreq run their default governors. **None is controlled** (no sudo);
    everything is recorded per run.

## Software (fixed)

- **Code:** the runs execute at the commit that adds this file, on the
  board's checkout synced by git bundle (tracked tree clean). Each run
  records `git_commit` and `git_dirty`.
- **Model:** `artifacts/kws_logits_rk3576.rknn`, SHA256 `d8f1bd2e…f2249`
  (Stage 1–5). Runtime: librknnrt 2.3.2 at `/usr/lib/librknnrt.so`, SHA256
  `d31fc19c…738e8`. RKNN-Toolkit-Lite2 2.3.2.
- **Detector:** the frozen Stage 4 parameters (SHA256 `2c277491…eedac`).
  The front end is `scripts/mfcc.py`, single-threaded.
- **Capture:** `artifacts/ea_capture`, binary SHA256 `4efda832…4670`, built
  from `capture/ea_capture.c` SHA256 `98e0b638…6b49` (the current source;
  edge-audio `23b64ff`).

## Arms

| Arm | ALSA period / buffer (samples) | Compute | Evaluator wakes |
|---|---|---|---|
| I0 | no capture, no pipeline | none | — (idle reference) |
| A0 | 320 / 3200 (20 ms) | every frame on arrival | 50/s (frame reads) |
| B200 | 320 / 3200 | burst every 200 ms | 5/s |
| B1000 | 320 / 3200 | burst every 1000 ms | 1/s |
| C200 | 3200 / 6400 (200 ms) | on arrival (5 frames per period) | 5/s |
| C1000 | 16000 / 32000 (1 s) | on arrival (50 frames per period) | 1/s |

The capability probe (not data, below) showed the driver grants each of these
period/buffer requests exactly. A0 is the Stage 4b/5 configuration. All
pipeline arms:
- run `live_eval.py --mode run --backend rknn --source alsa --cpus 4-7
  --save-pcm` for 600 s of capture;
- warm up with 30 calls before capture starts;
- use a burst-mode pipe capacity of 1 MiB, with a hard minimum of two
  bursts of frames.

I0 brackets a 600 s sleep with two residency snapshots.

**Schedule.**
- **Order:** two passes, with the arms shuffled per pass by
  `random.Random(6 * 10 + pass)`. The second pass is the independent repeat.
  - Pass 1: I0, B200, C1000, C200, A0, B1000
  - Pass 2: B200, C1000, B1000, I0, A0, C200
- **Settle:** 30 s before each arm.
- **After both passes:**
  - every pipeline run is recomputed offline (below);
  - then sub-experiment W runs twice, 30 s apart.
- **Execution:** the whole sequence runs unattended
  (`scripts/kws_stage6_board.sh run-all`).

## Measurands

### Per pipeline run

- **Integrity:** zero loss. That means no adapter gap samples, no queue
  overflow or discontinuity events, and capture samples = frames × 320.
- **Configuration:** the negotiated ALSA period and the burst setting are the
  registered ones.
- **Recompute (invariance):** `live_eval.py --mode recompute` evaluates every
  window again, offline and continuously, from the run's saved audio. It uses
  the same model, warm-up and detector.
  - Logits are compared bit for bit, and detector states and decisions for
    equality.
  - Stage 4b showed the NPU returns bit-identical logits for identical input,
    so equality here shows the knobs moved evaluation instants only.
- **Latency, primary: sample-to-decision L_sd** = t_decision − t_capture(e).
  - t_capture(e) = t_hw − (hw_pos − e) / 16 kHz is when window-end sample e
    was captured, according to the driver's (hardware position, timestamp)
    pair. Both clocks are CLOCK_MONOTONIC.
  - L_sd includes the time a sample waits in the DMA buffer before its period
    is published.
- **Latency, secondary:** acquisition-to-decision L_ad (Stage 4b's
  definition). It excludes the DMA wait.
- **Detection latency on the stream's sample clock is invariant by
  construction.** The user-facing delay added by duty cycling is L_sd.
- **Residency (OS-reported counters, not power):** `scripts/residency.py`
  deltas between a snapshot taken after warm-up, before capture starts, and
  one taken after capture ends, before the backend closes.
  - cpuidle per CPU (WFI, `cpu-sleep`): entries and time.
  - cpufreq time at each frequency and transitions.
  - devfreq time at each frequency (NPU, DDR).
  - NPU runtime PM active and suspended time.
  - `/proc/interrupts`, `/proc/stat` context switches and interrupts.
  - The evaluator's main-thread voluntary context switches.
- **Cluster aggregation:** the scheduler moves the pinned threads between a
  cluster's cores, so cpuidle is reported as cluster means of shares (A72:
  CPUs 4–7; A53: 0–3) and cluster sums of idle entries per second, never
  per core.

### Sub-experiment W (NPU wake-up), `scripts/npu_wake.py`

- **Model and input:** the same model, on a fixed input (seeded noise through
  the MFCC), after 30 warm-up calls, pinned to CPUs 4–7.
- **Trials:** 50 per gap at gaps 0, 10, 20, 50, 100, 200, 500, 1000, 2000 and
  5000 ms, in a seeded random order (seed 6).
- **Per trial:**
  1. sleep for the gap;
  2. read the NPU's runtime PM status and counters;
  3. time one synchronous call with `perf_counter_ns`;
  4. read the status and counters again.
- **Label:** `inference_us` is call wall time, not accelerator time.
- **Invocations:** two, `w1` and `w2`.

## Predictions (each must hold in both passes, or both W invocations)

The intervals and bands are implemented exactly in
`scripts/kws_stage6_analyze.py` (`latency_bounds_ms`, `evaluate`,
`evaluate_w`), committed with this file.

- **P1, integrity and invariance:** every pipeline run is loss-free and
  configured as registered. Every recompute has bit-identical logits and
  identical decisions.
- **P2, latency.** For each arm, median L_sd lies in the interval below.
  - **A0:** [0, 20] ms.
  - **B and C arms:** for batching interval I (B: the burst T; C: the
    period P), [I/2 − 40, I/2 + I/4 + 20] ms. That is [60, 170] ms for B200
    and C200, and [460, 770] ms for B1000 and C1000.
  - **Derivation:** a batch holds I / 40 ms window ends. They wait
    (n − 1)·40, …, 40, 0 ms, plus a phase φ ∈ [0, 40) ms. φ is 0 for C (the
    period boundaries fall on the window grid), and fixed but arbitrary
    within a B run (the drain grid runs on CLOCK_MONOTONIC). The median
    wait is I/2 − 20 + φ. Queueing behind a batch's earlier windows only
    adds to it; the upper slack allows window compute of up to about 20 ms
    at the lowest CPU frequency.
- **P3, evaluator wakeups:** in every B and C arm, the evaluator main
  thread's voluntary context switches per second are ≤ 0.6 × A0's in the
  same pass. Rationale: the floor is one blocking NPU wait per inference,
  25/s; continuous reading adds 50 frame reads per second.
- **P4, manipulation check of the ALSA period:** the busiest DMA-controller
  interrupt line fires capture samples / P times, within 1% + 3, in every
  pipeline arm (P = 320, 3200 or 16000).
- **P5, busy share unchanged:** the A72 cluster's mean share of the interval
  outside idle states differs from A0's by at most 0.01 (absolute) in every
  B and C arm. Rationale: the same windows are computed.
- **P6, `cpu-sleep` share unchanged:** the A72 cluster's mean `cpu-sleep`
  share differs from A0's by at most 0.01 in every B and C arm. Rationale:
  the platform exposes no state deeper than `cpu-sleep`, which has a 900 µs
  target residency. A0's idle gaps (about 36 ms between hops) already exceed
  that forty-fold, so batching cannot buy deeper idle, only fewer entries.
- **P7, wakeups fall:** A72 idle-state entries per second are
  ≤ 0.6 × A0's in C1000 (all three capture-path threads wake once per
  second instead of 50 times), and below A0's in B1000 (only the
  evaluator's frame reads are removed).
- **P8, NPU runtime PM:**
  - the NPU's active share is ≥ 0.95 in A0 (40 ms between calls is too short
    for it to suspend);
  - it is lower than A0's by ≥ 0.05 in B1000 and in C1000 (about a second
    without calls between batches).
- **W1, suspend threshold:** per invocation, the fraction of calls that
  found the NPU suspended never decreases with the gap. It is 0 at gap 0 and
  1 at 5000 ms.
- **W2, resume cost:** per invocation, calls that found the NPU suspended
  have a longer median call time than calls that found it active.

I0 carries no prediction. It is the idle reference: pipeline residency
minus idle residency is reported descriptively.

## Disclosures: what was seen before this file

- **Capability probe (not data):** 3 s captures requesting period/buffer
  320/3200, 1600/3200, 3200/6400, 8000/16000, 16000/32000 and 32000/64000.
  All six were granted exactly, with zero loss. This fixed the C arms.
- **Smoke run (not data):** 20 s each of A0, B1000 and C200 plus two
  recomputes, run to check the tooling end to end. The tree was dirty with
  the uncommitted board script and W tool. Observed:
  - zero loss, and recompute bit-identical;
  - median L_sd 4.0 / 602 / 94.5 ms;
  - A72 busy share 0.0398 / 0.0389 / 0.0394;
  - A72 `cpu-sleep` share 0.9542 / 0.9574 / 0.9591;
  - A72 idle entries 406 / 323 / 157 per second;
  - NPU active share 0.996 / 0.887 / 0.988;
  - evaluator voluntary context switches 75 / 25 / 30 per second;
  - SAI DMA interrupts 1000 / 1000 / 100.
- **What the smoke changed:** a planned prediction that batching raises
  `cpu-sleep` share was replaced, after the smoke, by P5–P7. P5–P7 rest on
  the mechanism above (the platform's idle-state table), not on the smoke's
  values, but the reader should weigh them knowing the smoke was seen.
- **The P2 lower bound** for B arms was corrected from I/2 to I/2 − 40 from
  the phase argument above, also after the smoke.

## Coverage — NOT measured

- Energy and power at every boundary (1, 2 and 3): **NOT measured** in
  Stage 6.
- NPU execution time on the device: **NOT measured**. `inference_us` is call
  wall time.
- Per-core attribution of residency: not claimed (cluster aggregates only).
- Thermal state: NOT measured. CPU and devfreq governors: uncontrolled,
  recorded.
- Acoustic response of the microphone: as in Stage 4b, unestablished. The
  quiet room means the detector is not expected to fire; decisions are
  checked for invariance, not accuracy.
- System suspend (s2idle/deep): out of scope. It stops capture, and it needs
  root.
