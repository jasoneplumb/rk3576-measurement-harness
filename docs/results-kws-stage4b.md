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

**Result (2026-10-21):** pre-registration commit `0947587`, pushed before
any registered board run. Every run executed the pre-registered code.

| Decisive quantity | Ambient live run (microphone, 1800 s) | Digital injection (evaluation stream, 663.7 s; invocation / repeat) |
|---|---|---|
| Capture integrity | **0 samples lost**, 0 events, 90,000/90,000 frames anchored | **0 lost**, 33,184/33,184 frames, both runs |
| Acquisition-to-decision latency L_ad, all windows (host monotonic clock) | **median 3.86 ms**, p95 13.05, p99 13.28, max **414.2 ms** (44,976 windows) | **median 3.86 / 3.86 ms**, p95 13.00 / 13.09, max **184.0 / 134.0 ms** (16,568 windows each) |
| L_ad, windows that fired | none fired | median 3.86 / 3.86 ms, max 13.6 / 13.4 ms (175 decisions) |
| Decisions | **0** in 30 min: 0/h, exact Poisson 95% upper bound 7.4/h | **identical to Stage 4**: same 175 decisions, 42/200 misses, 17 false activations, latency median 0.769 s on the sample clock |
| Difference from Stage 4, per hit (onset → decision on the monotonic clock, minus Stage 4's sample-clock latency) | — | median −5.5 / −4.8 ms, range −15.9 to +11.0 ms (158 hits) |
| Played-back reference | **pending operator** | |

- **The live path reproduces Stage 4 exactly.**
  - The evaluation stream, released at 16 kHz through `ea_capture`,
    edge-audio, the pipe, and the live pipeline, produced logits
    **bit-identical** to Stage 4's board run on all 16,568 windows, in both
    invocations.
  - Every decision and every ledger quantity is therefore identical.
  - Live acquisition adds L_ad (about 4 ms) on top of Stage 4's detection
    latency and moves no decision.
- **The microphone path is clean but heard nothing.**
  - 3600 s of live capture (soak plus ambient) lost no sample.
  - The capture clock ran **+37 ppm** fast against `CLOCK_MONOTONIC`.
  - Every one of the 180,000 frames was below edge-audio's −60 dBFS silence
    threshold. The loudest frame was −63.5 dBFS, and the peak sample 101
    LSB.
  - So the zero-decision ambient result is a result on the noise floor. The
    microphone's acoustic response is still unestablished; the operator
    step is the test.
- **One registered prediction missed: the L_ad maximum.**
  - It was predicted below 80 ms and reached 414 ms.
  - Rare synchronous inference calls of 40–412 ms, and evaluator-side read
    stalls of 38–115 ms, delay a few windows. Their backlog drains at about
    36 ms per window.
  - 20, 6, and 4 windows exceeded one hop (≤ 0.04%). No sample was lost:
    the backlog sat in the pipe, and edge-audio's queue never held a frame
    (depth 0).
- **L_ad is bimodal, and the CPU governor sets the mode.** Medians by A72
  frequency:
  - 3.84 ms at 2208 MHz (88% of ambient windows);
  - 5.92 ms at 1008 MHz;
  - 13.09 ms at 408 MHz (8%), where `ondemand` has clocked the cluster down
    under the 10% paced load.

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

### Runs and identity

`scripts/kws_stage4b_board.sh all` (`6955cbe2…8a86`) ran detached on the
exclusive board (`pgrep` empty), using `/usr/lib/librknnrt.so`
`d31fc19c…38e8` (2.3.2).

| Run | UTC | Load average (1 min) before → after |
|---|---|---|
| (a) soak | 21:40:07–22:10:07 | 0.02 → 0.12 |
| (b) ambient | 22:10:08–22:40:08 | 0.12 → 0.10 |
| (c) injection | 22:40:10–22:51:14 | 0.10 → 0.08 |
| (c′) injection repeat | 22:51:15–23:02:19 | 0.08 → 0.38 |

- **Code:** every run records `git_commit` `0947587`, the pre-registration
  commit.
  - The board copy received the tracked files, including the submodule's,
    and the git metadata as a bundle, then `git checkout -f`.
  - `git_dirty` is true. The cause is the same untracked files as in
    Stage 4 (macOS `._*` resource forks, an old `stage1_board.sh`); no
    tracked file was modified.
  - An earlier development sync had also left the submodule's worktree
    `.git` pointer file on the board, which broke `git status`. It was
    removed before the registered runs.
  - `live_eval.py` was `c0d3d1be…`.
  - `ea_capture` was `c25a62eb…0451`, built from `ea_capture.c` `8cca448b…`
    at edge-audio `23b64ff`. Its provenance file is embedded in every run
    record.
- **Placement:** every evaluator requested cpus 4–7 and read back 4–7. Every
  `ea_capture` child read back 4–7 from `/proc/<pid>/status`.
  `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`. Both cpufreq policies ran the
  `ondemand` governor.
- **Capture configuration**, from every `capture_meta.json`:
  - ALSA `hw:1,0` negotiated 16000 Hz, 1 channel, S16_LE, RW_INTERLEAVED,
    period 320, 10 periods, buffer 3200;
  - avail_min 320, start_threshold 1, stop_threshold = boundary;
  - tstamp ENABLE/MONOTONIC, no resampling; alsa-lib 1.2.8;
  - edge-audio 0.1.0-alpha, stream 16 kHz × 1, queue 100 frames, history 0;
  - mixer: `Main Mic` on, `Left Channel` 3 (+9 dB), recorded in full.
- **Identity:**
  - injections: stream `ef9c37f1…7c44`, model `d8f1bd2e…2249`, and
    parameters `2c277491…edac`, all checked at run start and again in the
    analysis;
  - ambient: the same model and parameters. Its delivered audio (57.6 MB,
    board-side and local only) is `07075db8…37f4`.
- **Analysis:** `make kws-stage4b-analyze` produced
  `results_kws_stage4b_analysis.json`, `386dbcff…a7b8`. Two runs gave
  byte-identical files.
  - One analysis-side addition came after the outcome was seen: the
    over-hop episode classification, described under rule 5.
  - The run path and every registered quantity are unchanged.

### Integrity (rule 1): passed in all four runs

| Run | Frames | Capture clock end | Lost samples | Events | Unanchored | `ea_capture` blocks pushed = popped = frames read |
|---|---|---|---|---|---|---|
| soak | 90,000 | 28,800,000 (1800.0 s) | 0 | 0 | 0 | 90,000 = 90,000 = 90,000 |
| ambient | 90,000 | 28,800,000 | 0 | 0 | 0 | 90,000 = 90,000 = 90,000 |
| injection | 33,184 | 10,618,880 | 0 | 0 | 0 | 33,184 = 33,184 = 33,184 |
| repeat | 33,184 | 10,618,880 | 0 | 0 | 0 | 33,184 = 33,184 = 33,184 |

- In every run the capture clock started at 0 and was strictly
  contiguous: no gap and no discontinuity flag.
- **ALSA:** no overrun recovery, short read, status failure, push failure,
  or write failure.
- The injection releases whole 320-sample blocks. The stream's trailing 306
  samples form a partial block and are not released. Stage 4 did not
  evaluate them either: its last window also ends at 10,618,880.

### Cadence and the capture clock (rule 2)

| | Soak | Ambient | Injection (paced file) |
|---|---|---|---|
| Block interval (`t_acquire`), median / p99 / range | 19.999 / 20.066 ms / 19.60–20.39 ms | 19.999 / 20.115 ms / 19.49–20.39 ms | 20.000 / 20.137 ms / 19.62–20.33 ms |
| Capture clock vs `CLOCK_MONOTONIC` (driver pairs) | **+37.42 ppm**, residual std 181 µs, max 573 µs | **+36.70 ppm**, residual std 24 µs, max 145 µs | −0.001 ppm (by construction) |
| Same, fitted on `t_acquire` | +37.42 ppm | +36.70 ppm | — |
| Driver → user (`t_acquire − t_hw`, zero-backlog blocks) | median 231 µs, max 395 µs | median 90 µs, max 435 µs | release → user: median 128 µs, max 503 µs |
| Frames with ALSA backlog / max backlog | 40 / 8 samples | 93 / 8 samples | — |
| edge-audio pop − acquire, median / max | 250 / 450 µs | 99 / 486 µs | 91 / 412 µs |
| edge-audio queue depth, max | **0 frames** | **0 frames** | **0 frames** |

- **The capture clock runs 37 ppm fast against the board's monotonic
  clock.** That is 3.6 ms per 100 s, consistent across two independent
  30-minute runs (+37.4 and +36.7 ppm).
  - It is inside the registered ±100 ppm.
  - Two consequences:
    - Converting capture samples to seconds at the nominal 16 kHz is off by
      0.0037%, far below every latency resolution in this stage.
    - For the played-back reference, the player's own clock adds a separate
      drift, which the alignment estimates.
- **Edge-audio's queue never held a frame.** The consumer thread always
  popped within 0.5 ms of acquisition. All waiting happened downstream, in
  the pipe (see rule 5).
- Descriptive, not tested: the soak, with no pipeline load, shows slower
  driver → user wakeups and wider clock-fit residuals than the ambient run.
  That fits an idle, down-clocked A72 cluster. Per-frame frequency was not
  recorded in the soak.

**Room level** (edge-audio §7.1 frame RMS):

| | Median | p99.9 | Max | Peak sample | Frames flagged silent (< −60 dBFS) | Clipped |
|---|---|---|---|---|---|---|
| soak | −71.8 dBFS | −69.1 | −63.5 | 101 LSB | 90,000 / 90,000 | 0 |
| ambient | −71.5 dBFS | −69.2 | −66.6 | 96 LSB | 90,000 / 90,000 | 0 |

**Nothing above the noise floor was captured in an hour.** No frame rose
20 dB above the median. Two explanations fit:
- the room was quiet;
- the onboard microphone path is not acoustically live at these mixer
  settings.

The data cannot separate them, so the microphone's acoustic response remains
**unestablished**. The noise does scale with the PGA gain (capture
verification), so there is an analog source.

### Ambient live run (rule 3): no decision

- **0 decisions** in 1800 s: 44,976 evaluated windows, no undefined window,
  no gap.
  - Rate: 0/h, exact Poisson 95% [0, 7.4]/h.
  - The highest smoothed keyword score in the run was **0.098**, far below
    the 0.85 threshold.
- **Scope:** this tests the deployed detector on the board's own noise
  floor, after the model's x / max(x) normalization has scaled that noise
  to full scale. It held.
  - It does not test acoustic false activations: the capture held no
    acoustic event (above).
  - Stage 4 likewise had no false activation on 364 s of silence and noise.

### Digital injection (rule 4): reproduces Stage 4 exactly

| | Injection | Repeat |
|---|---|---|
| Window schedule = Stage 4's 16,568 ends | yes | yes |
| Logits vs Stage 4 board run | **bit-identical** (max difference 0) | **bit-identical** |
| Decisions (time, class) vs Stage 4 | identical, 175 | identical, 175 |
| Misses | 42 / 200 = 21.0% [15.9, 27.2]%, the same events | identical |
| False activations | 17 (92/h), the same decisions | identical |
| Latency on the sample clock | median 0.769 s, p95 1.196 s, the same per event | identical |

**Determinism (rule 7):** the two injections made identical decisions and
produced bit-identical logits.

The live plumbing therefore makes no difference to what the model computes:
- edge-audio's framing, the 20 ms pacing, the pipe, the frame-by-frame ring
  pushes, and the gap-aware detector step;
- all of it delivers the same samples to the same windows as Stage 4's file
  reader.

What Stage 4b adds is time on the monotonic clock.

### Latency (rule 5)

**L_ad, all windows** (t_decision − t_acquire of the window's last block,
`CLOCK_MONOTONIC`):

| Run | Windows | Median | p95 | p99 | p99.9 | Max | Windows > 40 ms |
|---|---|---|---|---|---|---|---|
| ambient (microphone) | 44,976 | **3.86 ms** | 13.05 | 13.28 | 16.3 | **414.2** | 20 (0.044%) |
| injection | 16,568 | **3.86 ms** | 13.00 | 13.20 | 16.0 | **184.0** | 6 (0.036%) |
| repeat | 16,568 | **3.86 ms** | 13.09 | 13.30 | 16.3 | **134.0** | 4 (0.024%) |

- **Windows that fired** (injection, 175 each): median 3.86 / 3.86 ms,
  p95 12.97 / 13.07 ms, max 13.64 / 13.36 ms. No decision was delayed by an
  over-hop episode.
- **By A72 frequency** (descriptive; frequency read right after each
  decision):

  | A72 frequency | Ambient windows | Ambient L_ad median / p95 | Injection windows | Injection L_ad median / p95 |
  |---|---|---|---|---|
  | 2208 MHz | 39,495 (88%) | 3.84 / 4.31 ms | 15,044 | 3.85 / 4.23 ms |
  | 1008 MHz | 1,773 | 5.92 / 6.07 ms | 65 | 5.85 / 6.08 ms |
  | 408 MHz | 3,708 (8%) | 13.09 / 13.40 ms | 1,459 | 13.02 / 13.53 ms |

  - The `ondemand` governor, under a pipeline that keeps one core busy
    about 10% of the time, sets L_ad's mode.
  - The p95 is the 408 MHz mode.
  - With a fixed `performance` governor (root needed, not tested), the
    distribution would be expected to collapse toward 3.8 ms.
- **At 2208 MHz the budget is the Stage 4 window:** ambient stage medians
  are MFCC 1523 µs, inference call 1374 µs, and total 3584 µs. About 0.3 ms
  is acquisition plumbing: driver → user ~0.1 ms, pop ~0.1 ms, and the pipe
  and read ~0.1 ms.

**Over-hop episodes** (post hoc, added after the outcome; descriptive).
Consecutive windows with L_ad > 40 ms form an episode, and its later
windows are catch-up behind the first. The first window's cause is
classified from its own records:

| Run | Episode (first window, windows, max L_ad) | Cause |
|---|---|---|
| ambient | 709 (1, 56 ms), 1933 (1, 47 ms), **7416 (11, 414 ms)** | synchronous inference call of 47.5, 44.9, **411.7 ms** |
| ambient | 21578 (1, 42 ms), 25472 (1, 41 ms) | inference call of 39.9 and 31.2 ms (the latter at 408 MHz), plus the rest of the window |
| ambient | 16570 (1, 43 ms), 21453 (1, 43 ms), 41260 (3, 119 ms) | **evaluator read stall:** the frame waited 39, 38, and 115 ms before `live_eval.py` read it, while `ea_capture` had popped it within 0.15 ms and the window itself took 3.5–5.6 ms |
| injection | 629 (5, 184 ms), 708 (1, 52 ms) | inference call of 181.4, 48.1 ms |
| repeat | 8930 (1, 70 ms), 16303 (3, 134 ms) | inference call of 67.5, 131.5 ms |

- **Long synchronous inference calls recur:**
  - Stage 4's board runs had 52–69 ms calls (5 over 40 ms in two runs).
  - Here: 3 in 30 min of microphone, and 2 + 2 in the two injections.
  - The largest was 411.7 ms, the longest call recorded in this
    repository's KWS stages.
- **They are not tied to stream content.** The two injections deliver
  bit-identical windows, yet their long calls fell at windows 629 and 708
  vs 8930 and 16303. Stage 4's apparently repeatable positions were
  probably repeatable elapsed times in an unpaced loop at equal speed (not
  tested). The cause is still unidentified.
- **Evaluator read stalls** happen with no inference involved. The soak,
  which runs no model, also had 10 frames read more than 5 ms late (max
  58.7 ms). The cause is unidentified; candidates are the per-frame JSONL
  and WAV writes to the SD card, and Python's garbage collector.
- **The stalls are absorbed without loss, and they recover:**
  - Frames wait in the pipe: 64 KiB is ≈ 94 frame records, ≈ 1.9 s.
  - Behind the pipe, edge-audio's 2 s queue never held a frame.
  - The backlog drains at ≈ 36 ms per window: 40 ms of real time minus a
    ≈ 3.6 ms window. The 414 ms stall cleared within 11 windows (0.44 s).
  - A stall longer than about 3.9 s (pipe plus queue) would become an
    announced `QUEUE_OVERFLOW` loss. That bound follows from the
    configuration and was not reached or tested.

**Difference from Stage 4 on the injected reference** (per hit, both
injections; 158 hits each):

- onset → decision on the monotonic clock: median 0.764 / 0.766 s, p95
  1.187 / 1.187 s;
- minus Stage 4's sample-clock latency (decision − onset) / 16 kHz: median
  **−5.5 / −4.8 ms**, p95 +3.7 / +3.1 ms, range −15.9 to +11.0 ms.

That difference is L_ad minus the onset's block quantization q ∈ [0, 20 ms)
(observed 0.06–19.75 ms), as registered. Live acquisition moves the
end-to-end detection time by milliseconds. Stage 4's sample-clock detection
latency (median 0.77 s) dominates.

### Online = offline (rule 6): held

In every pipeline run, replaying the recorded logits through the same
detector step reproduced every state and every decision (time, class). The
replay ran on x86-64. Float64 scores differed from the board's by at most
8.7e-19 (ambient) and 2.2e-16 (injections), as in Stage 4. They were
reported, not compared bit for bit.

### Predictions vs outcome

| Registered prediction | Outcome |
|---|---|
| Zero loss in every run | **Held:** 0 samples lost in 3600 s of microphone and 2 × 663.7 s of injection |
| Capture clock within ±100 ppm of 16 kHz | **Held:** +37.4 / +36.7 ppm |
| Ambient: zero decisions | **Held:** 0 in 1800 s, max score 0.098. The capture held no acoustic event, so this is a noise-floor result. |
| Injection: logits bit-identical to Stage 4, identical decisions | **Held:** both runs |
| L_ad median ≈ 4 ms | **Held:** 3.86 ms in all three runs |
| Bimodal, p95 near 14 ms (the 408 MHz mode) | **Held:** p95 13.0–13.1 ms, the 408 MHz mode |
| L_ad max below 80 ms | **Missed:** 414.2 / 184.0 / 134.0 ms, from inference calls up to 411.7 ms |
| No window over 40 ms except at long inference calls | **Missed** in the ambient run: 3 of 8 episodes (5 windows) were evaluator read stalls |
| Injected onset → decision on M minus Stage 4 latency within about −20 to +80 ms | **Held:** −15.9 to +11.0 ms |

### Provenance

| Item | Value |
|---|---|
| Pre-registration commit | `0947587` (pushed before any registered run) |
| edge-audio | submodule `edge-audio/` @ `23b64fff2dbfac08a77179514b8b5a5d349eb5c4`; ctest 15/15 on arm64 |
| `ea_capture` binary / source (registered runs) | `c25a62eb…0451` / `ea_capture.c` `8cca448b…`, `CMakeLists.txt` `899714ae…` |
| `ea_capture` after review (for the pending playback run) | `4efda832…4670` / `ea_capture.c` `98e0b638…`. Two stop-path fixes, both on paths the registered runs (stopped by duration or end of file) never took: (1) an EINTR from a requested stop during `snd_pcm_readi` was recorded as an adapter fault and exited 1; (2) the paced-WAV adapter released the block whose sleep a stop interrupted, up to 20 ms early. On the board, a SIGTERM 2 s in now exits 0 with `stop_reason` "signal" and no fault on both sources, and the WAV run released exactly 100 blocks. |
| Build image | `debian@sha256:854dd8ab…9f61` (linux/arm64): gcc 12.2.0, cmake 3.25.1, libasound2-dev 1.2.8-1+b1 |
| Run path | `live_eval.py` `c0d3d1be…`; board script `6955cbe2…8a86` |
| Evaluation stream / manifest | `ef9c37f1…7c44` / `13cb2d0d…f5cb` |
| Frozen parameters / model | `2c277491…edac` / fp16 logits RKNN `d8f1bd2e…2249` |
| Runtime library (board) | `/usr/lib/librknnrt.so` `d31fc19c…38e8` (2.3.2) |
| Ambient delivered audio (board-side, not committed) | `07075db8…37f4` (57.6 MB) |
| Analysis | `results_kws_stage4b_analysis.json` `386dbcff…a7b8`, rkbase `sha256:ecd5df33…4a00` |

Raw records, run records, the delivered audio, and the analysis JSON stay
out of git (`results_board_kws*`, `results_kws*`).

### Played-back reference: pending operator

Not run, not simulated. The instructions (above, "Played-back reference")
were posted on issue #3.
- **Prepared on the evaluation stream itself:** the alignment was checked
  on a synthetic capture: the stream delayed 23.4 s, resampled +37 ppm,
  attenuated 26 dB, with 8 LSB noise added.
  - It recovered the offset exactly and the drift as +37.1 ppm.
  - Probe correlations were 0.85 and 0.90, against the registered 0.3.
- **The ambient finding sharpens what this run must show first:** that the
  onboard microphone hears the loudspeaker at all. A capture still below
  −60 dBFS would answer "no" before any ledger.

### What this does not show

- **Acoustic behavior:** the microphone's response, acoustic false
  activations, and the played-back difference from Stage 4 are pending the
  operator.
- **Latency outside L_ad:** the codec's ADC and filter group delay and the
  acoustic path are not measured. Nor is the DMA accumulation of a block's
  earlier samples, which does not enter L_ad.
- **Device-side times:** NOT measured. `inference_us` is synchronous call
  wall time.
- **A controlled-frequency latency:** the governor was `ondemand` and not
  controllable without root. L_ad is reported per observed frequency.
- **The cause of the long inference calls and of the evaluator read
  stalls:** not identified.
- **Loss behavior under a stall longer than ≈ 3.9 s:** not exercised.
- **Long-term capture stability:** 30-minute runs only. edge-audio's own
  4-hour soak (K-03) applies to its own target and is not claimed here.
- **Energy:** NOT measured at any of the three boundaries.

## Addendum (2026-10-22 UTC): operator session and a silent reference channel

The operator ran the played-back reference interactively with the
orchestrating session. Four capture attempts did not produce an accepted
comparison. This addendum documents them and the board's audio pitfalls they
exposed. It also brings up a **silent channel that is not acoustic**, the
SAI1 wired digital loopback, and runs the registered playback test case
through it.

### Channel definition (fixed before the loopback run)

This is the only new pre-registration. The registered Stage 4b rules
("Played-back reference") apply unchanged: integrity as in rule 1; alignment
accepted only if both probes reach a normalized correlation ≥ 0.3 and the
drift is within ±1000 ppm; misses by exact McNemar on the 200 paired events
against Stage 4; false activations by the exact conditional binomial test;
latency per event on events both hit; no parameter retuned.

**Wired digital loopback** (`scripts/kws_stage4b_board.sh playback-loopback`):
- **What it is:** the RK3576 SAI1 playback serializer (SDO0) routed into its
  own capture input (SDI0), inside the SoC. One clock domain, no codec, no
  sound. It is **not** an acoustic channel, and its result is not an
  acoustic result.
- **Mixer** (card 1, `amixer -c 1 cset name=<control> <value>`; set, read
  back, and guarded by the script):

  | Control | Value |
  |---|---|
  | `SAI1 SDI0 Loopback Switch` | 1 (Enable) |
  | `SAI1 SDI0 Loopback Src Select` | 0 (From SDO0) |
  | `SAI1 SDI0 Loopback I2S LR Switch` | 0 (Disable: both slots carry the loopback) |
  | `SAI1 Receive Mono Switch`, `SAI1 Transmit Mono Switch` | 0, 0 (Disable) |
  | microphone controls (unused by this channel) | the registered state: `Main Mic Switch` on, `Headset Mic Switch` off, `Left PGA Mux` 2 (DifferentialL), `Differential Mux` 0 (Line 1), `Left Channel Capture Volume` 3 |

- **PCMs** (`capture/es8388_loopback.conf`, loaded through
  `ALSA_CONFIG_PATH`; `~/.asoundrc` is not used):
  - capture `es8388_lb_capture`: a `route` view of `hw:1,0` at 2 channels,
    S16_LE, 16 kHz, delivering slot 0 as mono to `ea_capture`;
  - playback `es8388_lb_play`: a `route` view of `hw:1,0` at 2 channels,
    putting the mono evaluation stream on both slots.
  - Both are channel maps only: no rate or format conversion.
  - Why 2 channels: on this SAI, a 1-channel stream on either side of the
    duplex pair is not faithful (bring-up below).
- **The switch latches.** `Disable` written while the SAI is idle is lost:
  the control reads Disable, but the capture input stays on the idle
  serializer and delivers digital zero. Written while a capture runs, it
  takes effect and persists. `Enable` takes effect when written idle. The
  script therefore disables the loopback during a running capture, and checks
  that the ADC then delivers non-zero samples (on exit of a loopback run and
  before every microphone run).
- **Pre-flight:** a 5 s probe of the frozen channel
  (`scripts/loopback_probe.py`) runs right before the capture and must be
  faithful, or the run is not started.
- **Played file:** `artifacts/kws_stage4/eval_stream.wav` (`ef9c37f1…7c44`,
  checked by the script before playback), by `aplay`, starting 5 s after
  `live_eval` has written its first frame record. The capture lasts 780 s.
- **Everything else as registered:** `live_eval.py --mode run`, the frozen
  model and parameters, A72 pinning, period 320, buffer 3200.
- **Analysis:** `make kws-stage4b-analyze`. The registered acceptance rule,
  the McNemar and binomial comparisons, and the both-hit latency were not
  implemented in `live_eval.py --mode analyze` when Stage 4b merged. They were
  added (`alignment_accepted`, `compare_playback`) and committed with this
  definition, before the run. The descriptive
  `delivered_vs_reference_at_offset` check counts the captured samples
  identical to the reference at the aligned offset.
- **Prediction (not a gate):** alignment accepted with drift 0 ppm (one
  clock), delivered audio identical to the reference except a few
  milliseconds at the end of playback, and a ledger close to Stage 4's. It
  will not be bit-identical: the capture's window grid falls at an arbitrary
  phase of the stream (offset mod 640 samples), unlike Stage 4's file reader.
