# MLPerf Tiny KWS — Stage 4b: live microphone acquisition (issue #3)

Stage 4 streamed a pinned file through the KWS pipeline, unpaced. Stage 4b
replaces that file with the board's own microphone. Audio now arrives at
16 kHz, on a second clock, through an acquisition boundary that can lose data.

The decisive measurements are:
- **acquisition-to-decision latency:** from the instant the capture process
  holds a window's last sample to the instant the detector has emitted its
  state for that window, on one declared clock;
- **the difference from Stage 4** on the same reference signal.
  - **Digitally:** Stage 4's evaluation stream, released in real time
    through the same capture path minus the microphone.
  - **Acoustically:** the stream played into the microphone. This step
    needs the operator and is pending.

This document is committed in two steps, as in Stages 1–4:

1. **Pre-registration** (this section through "Played-back reference"):
   - the edge-audio decision;
   - the capture verification;
   - the timestamp domains and latency boundaries;
   - the configuration;
   - the decision rules and predictions.

   It was committed and pushed **before** any registered board run. The smoke
   runs listed below were development runs.
2. **Outcome** (appended afterwards). The Stage 4 detector parameters are
   frozen and are not revisited.

## Pre-registration

### The acquisition boundary: edge-audio, evaluated and adopted

[edge-audio](https://github.com/jasoneplumb/edge-audio) is a C11 audio-ingest
component with its own normative `SPEC.md` (v0.6). Its contract matches this
stage's acquisition boundary item for item:

| This stage needs | edge-audio provides |
|---|---|
| One sample clock for window ends, gaps, and decisions | `first_sample_index` on every frame. It is the authoritative timing; wall clock is metadata only (R-01, R-07). |
| Loss announced, never silent | Bounded drop-oldest queue: one `QUEUE_OVERFLOW` event per episode with its frame count (K-04). Adapter gaps arrive as `DISCONTINUITY` events, sized from hardware counters, never wall clock (E-03, D-09). The next frame carries `discontinuity = true` (I-002). |
| The clock stays aligned to capture time across loss | The clock advances by the gap (D-09), so the refractory period and window grid stay on capture time. |
| 16 kHz mono S16_LE, no conversion in the core | PCM_S16LE only. The adapter delivers the stream's rate and channels (R-02, D-13). Frames are 20 ms = 320 samples (K-06), and 640-sample hops are whole frames. |
| Capture never waits on inference | I-003: a slow consumer overflows the queue; it never stalls capture. |
| Hardware details behind one boundary | The source adapter (C-05). The ALSA code is the only ES8388-specific part. |

**Evaluation of cost and blockers.**
- **No ALSA adapter upstream.** The component ships simulated and ESP-IDF
  adapters. The ALSA adapter and a paced-file adapter are this repository's
  `capture/ea_capture.c`, about 600 lines of C.
- **The board cannot build it.** The board has gcc but no CMake, no ALSA
  headers (`libasound.so.2` only), no g++, and no sudo.
  - `scripts/build_capture.sh` (`make capture-build`) builds it natively in
    the pinned arm64 Debian bookworm image that `make rknn-benchmark` already
    uses (glibc 2.36 and gcc 12, as on the board).
  - The binary links `libasound.so.2` by soname.
  - The same container builds edge-audio's own CMake project and runs its
    ctest suite: **15/15 passed on arm64**.
- **Fit:** no contract mismatch was found, and the adapter needed no change
  to the component. **Adopted.**

**Pin and provenance.**
- **Submodule** `edge-audio/` at the repository root, pinned to
  `23b64fff2dbfac08a77179514b8b5a5d349eb5c4` (v0.1.0-alpha plus the
  M5StickS3 adapter fixes; edge-audio's `main` at adoption).
- **Build check:** `build_capture.sh` refuses to build if the checkout
  differs from the gitlink or has local changes.
- **Provenance file:** `artifacts/ea_capture.provenance.json` (gitignored,
  like every binary) records:
  - the commit;
  - the ctest summary;
  - the SHA256 of `capture/ea_capture.c` and `capture/CMakeLists.txt`;
  - the build image digest;
  - the package versions (gcc 12.2.0-14+deb12u1, cmake 3.25.1, libasound2-dev
    1.2.8-1+b1, libc6 2.36-9+deb12u14);
  - the binary SHA256.
- Every run record embeds that file and the SHA256 of the binary that ran.
- **CI is unaffected.** `make validate` and `make test` need no C build
  and no submodule checkout. The repository is private, so CI does not fetch
  it.

**What is not adopted:**
- **History (O-1):** off (`history_capacity = 0`).
- **The `.earc` recorder:** a test-support file upstream. Delivered audio is
  kept as a WAV board-side, with its frame indices in `frames.jsonl`.
- **The component's 4-hour soak (K-03):** that is edge-audio's own
  conformance gate on its target. This stage runs a 30-minute soak (below)
  and claims nothing about four hours.

### Capture verification (before any pipeline code)

- **Device:** `card 1: rockchip-es8388`, device 0 (`dailink-multicodecs
  ES8323 HiFi-0`).
  - Its hardware ranges: S16_LE or S24_LE, 1–2 channels, 8–96 kHz.
  - **16 kHz mono S16_LE is native**, so there is no resample path.
    `rate_resample` is off, and the run refuses any other negotiated rate.
- **Which input is the onboard microphone.**
  - The device tree's `rockchip,audio-routing` maps `LINPUT1`/`LINPUT2` ←
    "Main Mic" and `RINPUT1`/`RINPUT2` ← "Headset Mic".
  - The left PGA is on `DifferentialL`, and the differential mux on Line 1.
  - A mono capture returns the left channel. Raising the left PGA from step
    3 to 8 moved mono capture from 7.9 to 40.6 LSB rms, exactly as the
    stereo left channel did, while the right channel stayed near 7 LSB.
- **Noise floor** (5 s, PGA step 3 = +9 dB, quiet room): 7.9–8.0 LSB rms,
  −72 dBFS.
  - The left noise scales with the PGA gain: 3.0, 7.9, and 40.1 LSB at steps
    0, 3, and 8. So there is an analog source ahead of the PGA; this is not
    just the ADC's own floor.
  - **The microphone's acoustic response is not established autonomously.**
    No sound source is available to the agent. Showing it is part of the
    operator step.
- **Mixer configuration**, set by the board script on every run and
  recorded in full (`amixer -c 1 scontents`) in every run record:
  - the `Main Mic` pin switch is **on**. It was off at boot; turning it on
    produced no measurable change in the noise;
  - `Left Channel` stays at **3 (+9 dB)**, the boot default. The gain is not
    tuned.

### Two timestamp domains (declared first)

| Domain | What lives there | Source |
|---|---|---|
| **S: capture sample clock** | frame indices, window ends, gaps, decision times, the refractory period | edge-audio `first_sample_index`: samples since `ea_start`, advanced across announced loss (D-09) |
| **M: host monotonic clock** | acquisition, driver, pop, read, and decision instants | `CLOCK_MONOTONIC` in ns: `clock_gettime` in `ea_capture`, `time.monotonic_ns()` in `live_eval.py` (implementation checked at run start). One clock on one board in one boot. |

**The only join between S and M** is one anchor per 320-sample block,
carried on its frame record:

| Anchor field | Definition |
|---|---|
| `t_acquire_ns` | M instant at which the capture process held the block in user space. ALSA: right after `snd_pcm_readi` returned its last sample. Injection: right after the scheduled release instant. |
| `hw_pos`, `t_hw_ns` | ALSA only: the driver's hardware write position (on S) and its timestamp (on M), from `snd_pcm_status` after the read (`tstamp_mode` ENABLE, `tstamp_type` MONOTONIC). Injection: the block end and the scheduled release time. |
| `backlog` | samples already captured behind this block in the ALSA ring (`avail` after the read) |

**Acquisition-to-decision latency**, for every evaluated window ending at
capture sample e:

  L_ad(e) = t_decision(e) − t_acquire(block ending at e)

- **Both terms are on M.**
  - `t_decision` is taken right after the detector has emitted its state for
    that window, whether it fired or not.
  - Window ends are multiples of 640, so the block ending at e holds the
    window's last sample.
- **L_ad covers:**
  - the consumer wake;
  - the edge-audio pop and the pipe;
  - the Python read and the ring buffer;
  - x / max(x), MFCC, and the synchronous inference call;
  - the softmax and the detector;
  - any queueing while the pipeline is behind.
- **It is reported for every window and separately for the windows that
  fired.** Every window ends in a detector verdict, and a quiet room should
  produce no firing windows at all.

**Reported alongside on M, descriptive:**
- **Driver to user space:** `t_acquire − t_hw` on blocks with zero backlog.
  There `hw_pos` equals the block end, so the pair needs no model.
- **Block cadence:** the distribution of successive `t_acquire` intervals.
- **Capture clock against M:** a least-squares fit of `t_hw` on `hw_pos`
  (and of `t_acquire` on block end), giving rate in Hz, ppm against 16 kHz,
  and the residuals.

**Event latency for the injected stream:**
- **Onset to decision on M:** t_decision(decision) − t_acquire(block holding
  the onset sample). The block quantizes the onset by up to 20 ms; that
  quantization is reported.
- **Difference from Stage 4:** that M duration minus Stage 4's S-domain
  latency, (decision − onset) / 16000.
  - Converting S to seconds at the nominal rate is exact here: the injected
    blocks are released on a schedule of exactly 20 ms per 320 samples.
  - The soak measures how far the live capture clock departs from nominal.
  - Expected: L_ad minus the onset quantization.

**Not measured:**
- the acoustic path;
- the codec's ADC and digital-filter group delay;
- the DMA period that accumulates a block's earlier samples before the
  driver publishes it. L_ad starts at the block's last sample, so this does
  not enter it;
- **any device-side time:** `inference_us` is synchronous call wall time,
  as in every stage.

**Never subtracted across domains:**
- **Stage times (`*_us`):** `perf_counter_ns` durations within one window.
  They are reported as cost and never added to the M instants.
- **Detection latency on S** (Stage 4's quantity) and **L_ad on M** are
  reported separately. Only the explicit difference above combines them,
  through the declared nominal-rate conversion.

### Configuration (fixed now)

| Item | Value | Why it matters |
|---|---|---|
| PCM | `hw:1,0`, RW_INTERLEAVED, S16_LE, 1 channel, 16000 Hz exact, no resampling | |
| ALSA period / buffer | **320 / 3200 frames (20 / 200 ms, 10 periods)**, requested and negotiated as such in the smoke runs | The period sets how often the driver publishes samples. The buffer is the longest adapter-thread stall the hardware tolerates before an overrun. |
| ALSA sw params | avail_min 320, start_threshold 1, stop_threshold = boundary (never stop on overrun) | An overrun is measured from the hardware pointer (avail > buffer), skipped with `snd_pcm_forward`, and announced as an edge-audio gap. |
| Read block | 320 samples = one edge-audio frame | Every frame comes from exactly one block, so every frame has exactly one anchor. |
| edge-audio stream | 16 kHz, 1 channel, queue **100 frames (2 s)**, history 0 | The queue is the longest consumer stall tolerated before drop-oldest. It mirrors Stage 4's 2 s ring. |
| Pipe to Python | Linux default 64 KiB (≈ 94 frame records) | It extends the queue. Any queueing shows up in L_ad and in each frame's `depth` (frames captured after it when it was popped). |
| Pipeline | Stage 4 unchanged: 32,000-sample ring, window 16000 / hop 640, `mfcc.py` (`2c046c54…b889`), fp16 logits RKNN `d8f1bd2e…2249`, float64 host softmax | |
| Detector | **frozen Stage 4 parameters** `2c277491…edac` (5 windows, threshold 0.85, refractory 32000 samples). `live_eval.py` refuses any other file. | |
| Placement | Evaluator and capture child on the A72 cluster (cpus 4–7). The child inherits the verified mask, read back from `/proc/<pid>/status`. | |
| Scheduling | SCHED_OTHER. `RLIMIT_RTPRIO` is 0 and there is no root, so no real-time priority. | |
| CPU frequency | the `ondemand` governor, **not controlled** (no root); the frequency of both policies is recorded after every window's decision | The smoke run showed it matters (below). |
| Warm-up | 30 discarded inference calls on a seeded noise window before capture starts | |

**Loss policy in the pipeline.**
- A window is evaluated only if all 16,000 of its samples were delivered
  after the last gap. The window grid stays on S.
- The detector's 5-window history is cleared when a window does not
  directly follow the previous evaluated one.
- The refractory period continues on S across a gap.
- The policy is pinned by unit tests. No loss is expected.

### Development runs (smoke, not evaluation)

These runs checked the plumbing on the board:
- 5 s of ALSA and 5 s of a seeded synthetic WAV through `ea_capture`;
- 60 s of live microphone through the full pipeline;
- 5 s of synthetic injection through the full pipeline.

No Stage 4 stream was played or injected.

| Smoke result (60 s live, full pipeline) | Value |
|---|---|
| Frames / loss / events / unanchored | 3000 / 0 / 0 / 0 |
| Negotiated ALSA | 16000 Hz × 1, S16_LE, period 320, buffer 3200 |
| Driver → user (`t_acquire − t_hw`) | median ~0.1 ms |
| Capture clock vs M | +1 to +35 ppm across fits and runs (5–60 s spans) |
| Room level | median −71.5 dBFS, max −67.7 dBFS (no acoustic event) |
| Decisions | 0 |
| L_ad | median 4.16 ms, p95 14.0 ms, max 39.3 ms |

The L_ad distribution is bimodal, and the cause was found in the smoke data:
- **Paced audio loads one A72 core about 10% of the time.** The `ondemand`
  governor then drops the cluster to 408 MHz.
- Those windows run every stage about 4× slower (MFCC 6.1 vs 1.6 ms), so
  L_ad ≈ 14 ms.
- Stage 4's unpaced loop kept the core busy and never saw this.
- That is why per-window frequency is now recorded. The governor cannot be
  changed without root.

### Protocol (board, `scripts/kws_stage4b_board.sh all`, detached)

- **Exclusive board:** `pgrep -f eval` and `pgrep -f benchmark` empty.
- **Board copy:**
  - Synced to the pre-registration commit: tracked files including the
    submodule's (`git ls-files --recurse-submodules`), git metadata by
    bundle, then `git checkout -f`.
  - `artifacts/ea_capture` and its provenance copied alongside, with the
    binary SHA256 checked.
- **Front end:** single-threaded (`OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`).

Runs, in order:

| Run | Source | Duration | Pipeline | Directory |
|---|---|---|---|---|
| (a) capture-path integrity soak | microphone, room audio | 1800 s | none (capture records only) | `results_board_kws_stage4b_soak` |
| (b) ambient live run | microphone, room audio | 1800 s | full, frozen detector; delivered audio kept board-side, SHA256 recorded | `results_board_kws_stage4b_ambient` |
| (c) digital injection | `eval_stream.wav` (`ef9c37f1…7c44`), released 320 samples per 20 ms on absolute `CLOCK_MONOTONIC` | 663.7 s | full | `results_board_kws_stage4b_inject` |
| (c′) repeat | same | 663.7 s | full | `results_board_kws_stage4b_inject_repeat` |

- **Raw evidence per run:** `frames.jsonl` (per frame: index, flags,
  anchors, backlog, depth, pop and read instants, level, peak; no audio),
  `windows.jsonl` (Stage 4's row plus `t_acquire_ns`, `t_decision_ns`,
  `acq_to_decision_us`, queue depth, cpufreq), `events.jsonl`,
  `capture_meta.json` (negotiated ALSA configuration and every counter), and
  `live_run.json` (hashes and provenance).
- **Analysis:** `make kws-stage4b-analyze` on the pulled directories,
  together with Stage 4's board run `results_board_kws_stage4`.

### Decision rules (fixed now)

1. **Integrity** (soak, ambient, each injection).
   - The capture clock starts at 0 and increases strictly. Consecutive
     frames are contiguous.
   - There are zero gaps, zero announced loss, and zero adapter faults, and
     every frame is anchored.
   - `ea_capture`'s counters agree: blocks pushed = frames popped = frames
     received.
   - Loss, if any, is reported with its events.
   - **Unexplained loss is an integrity failure:** a gap that differs from
     the announced loss, or a gap without the discontinuity flag.
2. **Cadence and clock**, reported without a threshold:
   - block-interval percentiles;
   - capture-clock rate against M (fits on the driver pairs and on
     `t_acquire`), in ppm, with residuals;
   - driver → user delay;
   - maximum ALSA backlog and maximum queue depth.
3. **Ambient outcome.**
   - The number of firing windows over 1800 s, as a false-activation rate
     with an exact Poisson 95% interval. Zero gives an upper bound of
     7.4/h.
   - **Any decision is a finding.** It is reported with its capture-clock
     time, class, score, and the frame levels around it. The saved audio
     stays board-side under its recorded SHA256.
4. **Injection reproduces Stage 4.**
   - Identity: stream `ef9c37f1…7c44`, model `d8f1bd2e…2249`, parameters
     `2c277491…edac`.
   - The window schedule equals Stage 4's 16,568 ends.
   - **Logits are bit-identical** to Stage 4's board invocation
     (`results_board_kws_stage4`) on every window.
   - Decisions (time, class) are identical, so the ledger is identical:
     misses, false activations, and S-domain latencies.
   - Equal decisions with unequal logits would be reported as exactly that.
5. **Latency**, in every run with a pipeline:
   - the L_ad distribution over all windows (median, p95, p99, max) and over
     firing windows;
   - the number of windows with L_ad > 40 ms (one hop);
   - descriptively, L_ad and per-window compute split by the A72 policy's
     frequency.

   Injection adds, per hit, onset → decision on M and its difference from
   Stage 4's S-domain latency.
6. **Online = offline.** Replaying the recorded logits through the same
   detector code, with the same gap rule, must reproduce every state and
   every decision (time, class). Float64 scores are reported as a maximum
   difference, not compared bit for bit, because the replay runs on x86-64
   (Stage 4's rule-3 lesson).
7. **Determinism.** The two injections must make identical decisions.
   Whether their logits are bit-identical is reported.

**Predictions (registered, not gates):**
- **Loss:** zero in every run.
- **Capture clock:** within ±100 ppm of 16 kHz against M. The smoke runs
  gave +1 to +35 ppm.
- **Ambient:** zero decisions. Stage 4 had no false activation on 364 s of
  silence and noise.
- **Injection:** logits bit-identical to Stage 4 and identical decisions:
  42 misses, 17 false activations, latency median 0.769 s on S.
- **L_ad:**
  - median ≈ 4 ms;
  - bimodal: the p95 sits in the low-frequency mode, near 14 ms;
  - max below 80 ms. Stage 4's rare 38–69 ms inference calls would appear
    here, with the queue absorbing them (depth ≤ 4 frames);
  - zero windows over 40 ms, except at such calls.
- **Injected onset → decision on M** exceeds Stage 4's S latency by
  L_ad − q, with q ∈ [0, 20 ms) the onset quantization. The difference
  should lie within about −20 to +80 ms.

### Played-back reference (pending operator)

The microphone cannot hear a file, so this step needs a person and a
loudspeaker. It is prepared, not run, and not simulated.

- **Reference to play:** `artifacts/kws_stage4/eval_stream.wav`.
  - 16 kHz mono int16, 663.7 s, SHA256 `ef9c37f1…7c44`.
  - Regenerated byte-identically by `make kws-stage4-streams`; also on the
    board at the same path.
- **Expected events:** `docs/kws_stage4/eval_segments.csv` (`13cb2d0d…f5cb`).
- **Board command** (the operator runs it, or the agent runs it on the
  operator's go):
  `nohup scripts/kws_stage4b_board.sh playback >
  results_board_kws_stage4b_playback_run.log 2>&1 < /dev/null &`.
  - It captures 780 s from the microphone through the full pipeline and
    keeps the delivered audio board-side.
  - Playback must start within 60 s of the command and run uninterrupted.
- **Analysis** (`make kws-stage4b-analyze`, which picks up
  `results_board_kws_stage4b_playback` when present):
  - **Alignment:** cross-correlation of the reference's first 2 s against
    the first 60 s of capture gives its capture-clock offset. A second probe
    at the reference's end gives the player-vs-capture clock ratio.
  - **Mapping:** the manifest is mapped onto the capture clock, with "room"
    segments before and after the stream.
  - **Ledger:** Stage 4's ledger and matching rules on the live decisions.
- **Rules for that run, fixed now:**
  - Integrity as in rule 1. A lossy capture is not aligned.
  - **Alignment:** accepted only if both probes reach a normalized
    correlation ≥ 0.3 and the drift is within ±1000 ppm. Otherwise the
    comparison is declared failed.
  - **Misses:** compared with Stage 4's 42/200 by exact McNemar on the 200
    paired events.
  - **False activations:** compared by the exact conditional binomial
    test.
  - **Latency:** per event, on events both hit, on S. L_ad as in rule 5.
  - **No parameter is retuned.** A worse acoustic result is the finding.

## Outcome

Pending: appended after the registered board runs.
