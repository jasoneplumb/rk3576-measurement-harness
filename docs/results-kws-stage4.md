# MLPerf Tiny KWS — Stage 4: deterministic-playback streaming pipeline (issue #3)

Stages 0–3 classified isolated one-second clips. Stage 4 is the first stage
that runs the model as a stream:
- a pinned audio stream is fed from a file through a ring buffer;
- a one-second window slides over it at a fixed hop;
- every window goes through the Stage 3 front end and model;
- a detection stage turns the per-window posteriors into decisions.

The decisive measurements are:
- the **detection-latency distribution**, event onset to decision, in one
  defined timestamp domain;
- **missed detections**;
- **false activations per hour**.

Each is reported for the host fp32 reference and for the deployed board fp16
pipeline.

This document is committed in two steps, as in Stages 1–3:

1. **Pre-registration** (this section through "Board protocol"): the
   timestamp domain, both streams and their manifests, the pipeline, the
   detection logic with its frozen parameters, the event-matching rules, and
   the decision rules. It was committed and pushed **before** any
   evaluation-stream run, host or board.
2. **Outcome** (appended afterwards). Evaluation-stream results are findings.
   The detection parameters are not revisited within this stage.

**Result (2026-10-21):** pre-registration commit `30f4a85`, pushed before
any evaluation-stream run, host or board.

| Decisive quantity (evaluation stream, 663.7 s = 0.1844 h) | Host fp32 (ORT) | Board fp16 (RKNN, A72) |
|---|---|---|
| Missed detections | **42 / 200 = 21.0%** (Wilson 95% [15.9, 27.2]%) | **the same 42 events** |
| False activations | **17 = 92 per hour** (exact Poisson 95% [54, 148]/h): 10 wrong-class during a positive, 7 on negative words, **0 on silence or noise** | **the same 17 decisions** |
| Detection latency, onset → decision (158 hits, stream clock) | **median 0.769 s, p95 1.196 s**, range 0.419–1.512 s | **identical on all 158 events** |
| Throughput (wall clock, not latency) | not an RK3576 quantity | **274 and 277 windows/s** against the 25 required: 11× real time |

- **Board fp16 = host fp32, decision for decision.**
  - Every decision time and class is identical, so every hit, miss, false
    activation, and latency is too (exact McNemar p = 1; conditional test on
    false activations p = 1).
  - The logits are not bit-identical: they differ by at most 0.026.
  - Per-window raw top-1 agrees on 16,563 of 16,568 windows. None of the
    five disagreeing windows changed a decision.
- **Deterministic:** the two board invocations produced bit-identical logits
  and identical decisions, and so did the two host invocations.
- **The registered predictions missed on detection quality.**
  - Misses were 21.0% against dev's 13.5% and the predicted range of about
    9–19%.
  - False activations were 17 against dev's 8.
  - The dev and eval intervals overlap, and no dev-vs-eval test was
    registered, so no difference is claimed. The frozen point was the best of
    252 on dev, so its dev score is optimistically biased (not tested here).
- **The model is not what got worse** (post hoc, descriptive). The window
  aligned with each positive clip classifies 182/200 = 91.0% [86.2, 94.2]%
  correctly, which is Stage 2's kws01 accuracy (91.9%) again.
  - 26 of the 42 misses are clips that window classifies correctly. The
    detection stage lost them: 21 of those reached a smoothed true-class
    score ≥ 0.5 but stayed below 0.85.
- **Decision rule 3, as written, failed on the board.** The online scores
  differ from the x86-64 replay by ≤ 2.2e-16 (float64 rounding across
  architectures) on 1,956 windows. Every state, decision time, and class is
  identical. This is not a pipeline defect, but the strict check failed and
  is reported as failed.

## Pre-registration

### One timestamp domain

Detection latency is defined on the **stream's sample clock** and nowhere
else.
- **Event onset:** the stream sample at which a positive clip starts. Speech
  Commands does not annotate where the word sits inside its one-second clip,
  so the clip's first sample is the only onset the dataset defines.
- **Decision time:** the end sample of the window that produced the decision
  (the first sample at which that window is complete).
- **Latency:** decision time − onset, in samples, divided by 16 kHz.
- **Why this domain:** playback is deterministic and unpaced (the file is read
  as fast as the pipeline consumes it). Sample time is therefore the only
  domain in which both onset and decision are defined and reproducible.
- **Hop quantization:** decisions fall on a 40 ms grid, while onsets fall
  anywhere. Each latency therefore carries a quantization in [0, 40) ms.
- **Wall time is kept separate.** Each window also records host wall-clock
  stage times (`perf_counter_ns`). They describe compute cost and throughput.
  They are never added to, subtracted from, or compared with detection
  latency. This is `docs/methodology.md`'s namespace discipline applied to
  streams.

### The streams

`stream_eval.py --mode build` (rkbase, no TensorFlow) builds two streams from
the two TFDS-pinned Speech Commands v2 archives (`kws_corpus.py --stage
fetch`). The build is byte-reproducible: two builds gave identical WAVs and
manifests.

**Sources.**
- **Test archive** (`cc2a00c1…1df`): the ten keywords (positives),
  `_unknown_` words (negatives), and `_silence_` clips.
  - The 1000 kws01 clips (Stages 2–3) are excluded from both streams.
  - Every test clip is exactly 16000 samples.
- **Train archive** (`af14739e…ff58`): only the six `_background_noise_`
  recordings (399.5 s in total).

**Development / evaluation split** (`SPLIT_SEED = 4`), disjoint by
construction and re-checked by the build:
- Speakers of the non-kws01 word clips are split in half (118 dev / 119
  eval).
- The non-kws01 `_silence_` clips are split in half (164 / 164).
- Each noise recording is split by sample position: the first half goes to
  dev, the second to eval.
- The two streams share no source audio and no speaker.

**Composition per stream** (seed 5 dev, 6 eval):
- 200 positives: 20 per keyword, from the stream's speakers.
- 100 negatives: `_unknown_` words.
- Every silence clip of the stream's half: 164 × 1 s.
- Every second of the stream's noise halves, cut into seeded sections of
  1.0–1.5 s: 157 dev / 158 eval sections, 199.7 s.

**Layout.**
- The 300 word clips are shuffled. Every gap between words holds one or more
  filler items (silence clips or noise sections), and so do the stream's
  start and end.
- Every filler item is at least one window (1 s) long. That makes the
  attribution of decisions to words unique (see "Event matching").
- Eval gaps: 1.00–3.11 s, median 1.04 s.
- Segments abut without crossfades. Each segment keeps its recorded level;
  nothing is scaled or mixed.

| Stream | Duration | Windows | Positives | Negatives | Silence | Noise | Speakers |
|---|---|---|---|---|---|---|---|
| dev | 663.70 s | 16,568 | 200 | 100 | 164 | 157 sections | 95 |
| **eval** | **663.70 s (0.1844 h)** | **16,568** | **200** | **100** | **164** | **158 sections** | **92** |

| Pin | SHA256 |
|---|---|
| `artifacts/kws_stage4/eval_stream.wav` (16 kHz mono int16, 21.2 MB) | `ef9c37f13f7140abad9c17b231dc6ae60780f782e030944f0647e86d488c7f44` |
| eval PCM samples | `edeb8e044766eba3a722107a270c212ea7b9fce97a85b3390d7c02c7f2601aad` |
| `docs/kws_stage4/eval_segments.csv` (the expected-events manifest: per segment kind, label, source, source offset, stream offsets, PCM SHA256) | `13cb2d0d11a95740472fd013ca2e0d7bdeb4e67f26e95dac48b25b2e5d12f5cb` |
| `artifacts/kws_stage4/dev_stream.wav` | `bbbde81867cdf73f67b27cc0ec4535f83f6c4208751661fc26056222815f811d` |
| `docs/kws_stage4/dev_segments.csv` | `8fbc750879b165e4245b32060a6635eac36cda299b8dd7d157b20c9b82be7c2e` |
| `docs/kws_stage4/streams.json` (sources, split, composition, all of the above) | `1bb7b0059f8a4bdeaeb11ec004df374620c948aa86f640ce86d186cdbd667e42` |

**Why about 11 minutes.**
- **Unique filler audio:** every second of filler is used once. The noise
  recordings (399.5 s) and the non-kws01 silence clips (328) are exhausted by
  two disjoint streams. A longer stream would have to repeat filler audio,
  and its false-activation exposure would no longer be independent seconds.
- **Support:** 200 positives give a miss rate with a Wilson 95% half-width of
  about ±5 percentage points at the dev rate.
- **Resolution of false activations per hour:** 0.1844 h of stream makes one
  false activation equal to 5.4 per hour. With zero events, the exact 95%
  upper bound would be 20 per hour. This resolution is stated with every rate;
  low-rate operating points (≲ 1 per hour) are out of this stream's reach.
- **Board time:** about 1 minute per pass at Stage 3's per-clip cost.

**Known caveats, visible before any evaluation run.**
- **The noise recordings are training material.** TFDS's train split holds
  five of the six `_background_noise_` files as 1 s silence examples, and
  `running_tap.wav` sits in its validation split. The model has seen this
  noise labeled as silence, so false activations on noise sections may be
  optimistic.
  - The `_silence_` test clips are test-split audio. None is a sample-exact
    cut of a noise recording (`exact_cuts`, recorded in `streams.json`). A
    scaled cut was not tested for.
- **The noise is not scaled.** `white_noise.wav` and `pink_noise.wav` are
  full-scale (RMS ≈ 10,900), far louder than the speech clips. Windows that
  straddle them are dominated by them after the model's x / max(x)
  normalization.
- **Dense spacing.** Word onsets are about 2 s apart. A refractory period
  started by one word can therefore reach into the next word's attribution
  interval. The ledger reports which events are refractory-exposed.

### The pipeline (`stream_eval.py --mode run`)

Per hop of 640 samples (40 ms), with `time.perf_counter_ns` boundaries:

| Stage | Boundary |
|---|---|
| `read_us` | `wave.readframes(640)` from the stream file → int16 |
| `ring_us` | push into a 32,000-sample ring buffer, copy out the newest 16,000 samples |
| `preprocess_us` | `mfcc.waveform`: x / max(x) on the window (the model's own normalization, applied per window) |
| `mfcc_us` | `mfcc.MfccFrontEnd.features` (Stage 3's extractor, SHA256 `2c046c54…b889`) |
| `inference_us` | `RKNNLite.inference` / ORT `session.run`: **synchronous call wall time, not NPU time** |
| `postprocess_us` | float64 host softmax of the 12 logits, then the detector |
| `total_us` | t0 → t6 |

- **Window schedule:** windows end at samples 16000, 16640, …; a trailing
  partial hop is not evaluated. The first 15,360 samples are pre-filled
  untimed.
- **Undefined window:** a window whose largest sample is ≤ 0 has no x / max(x).
  It is recorded with no logits, and it clears the smoothing history. No such
  window is expected in either stream.
- **Warm-up:** 30 discarded front-end + inference calls on the first window;
  then the file is rewound and the detector starts fresh.
- **Raw evidence per invocation:** `stream_rows.jsonl` (per window: end
  sample, peak sample, all 12 logits, score, keyword class, detector state,
  decision flag, stage times), hashed in `stream_run.json`. That record also
  holds the stream, parameter, and model SHA256s, the loop wall time, the
  requested and verified CPU affinity, cpufreq snapshots, and the loaded
  runtime library. No statistic is computed where the stream runs.
- **Models:**
  - Host: ORT 1.19.2 CPU fp32, single-threaded, on the logits ONNX
    `f54e2f32…e1de`.
  - Board: the fp16 logits RKNN measured in Stages 1–3, `d8f1bd2e…2249`
    (re-verified on the board copy).
- **Online and offline detection are the same code.** The detector runs
  inside the loop on the evaluation runs. `--mode analyze` replays it from the
  recorded logits (`detect`) and requires identical decisions and states.

### Detection logic and its frozen parameters

- **Score:** float64 softmax of the 12 logits (Stage 1's host-side pathway);
  the mean over the last N windows; score = the largest mean among the ten
  keyword classes, and the decision class is its argmax. Silence and unknown
  never trigger.
- **Decision:** fire when score ≥ threshold, unless fewer than
  `refractory_samples` have passed since the previous decision (of any class).
  No decision is made until N defined windows are buffered.
- **Tuning:** on the **development stream only**, host fp32
  (`results_kws_stage4_dev_host`, rows `8eb59d05…7110`), over a grid fixed
  before that run:
  - smoothing N ∈ {1, 2, 3, 4, 5, 6, 8};
  - threshold ∈ {0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99};
  - refractory ∈ {0.5, 1.0, 1.5, 2.0} s;
  - hop fixed at 40 ms, not tuned.
- **Objective:** minimize misses + false activations. Ties go to lower median
  latency, then higher threshold, then longer refractory, then fewer windows.

**Frozen:** `docs/kws_stage4/frozen_parameters.json`, SHA256
`2c277491d61bd37a505134418e6ff939eb250f87e3c4d7d3af001db6f6deedac`.

| Parameter | Value |
|---|---|
| window / hop | 16000 / 640 samples (1 s / 40 ms) |
| smoothing | **5 windows** (mean of the last 5 posteriors, a 160 ms span of window ends) |
| threshold | **0.85** |
| refractory | **32000 samples (2.0 s)** |

**Development-stream result at the frozen point** (host fp32; this tuned the
parameters, so it is not an estimate of anything):
- misses 27/200 = 13.5% (Wilson [9.4, 18.9]%);
- 8 false activations, 43.4/h (Poisson [18.7, 85.5]/h): 6 wrong-class during
  a positive, 2 on negative words, 0 on silence or noise;
- latency onset → decision: median 0.766 s, p95 1.138 s, range 0.363–1.459 s.
  Relative to the clip's end, the median is −0.234 s, so most decisions fire
  before the clip has finished playing;
- 111 of 200 positives were refractory-exposed (95 hits, 16 misses).

**Sensitivity (dev).** The optimum is flat: 14 grid points lie within 5
errors of it (`docs/kws_stage4/dev_grid.csv`, `f618859a…6988`). The refractory
sits at the grid's edge (2.0 s). A longer refractory cannot remove a duplicate
inside one event, because an event's attribution interval is itself 2 s long.
It can only mask the next word. With N = 5 and threshold 0.85, refractory
0.5 s yields 161 false activations, almost all duplicates.

### Event matching and the ledger

- **Attribution:** a decision at time t belongs to the word clip (positive or
  negative) that its window [t − 16000, t) overlaps. Every filler run is at
  least one window long, so at most one word qualifies. `ledger` refuses a
  layout where two would.
- **Outcomes**, in time order:
  - **hit:** the first decision of the event's class within its interval;
    latency = t − onset;
  - **wrong_class:** a decision of another keyword during a positive;
  - **duplicate:** a further decision of the right class during an event
    already hit;
  - **negative_word:** any decision during an `_unknown_` word;
  - **filler:** no word in the window. It is attributed to the silence or noise
    segment that contributes the most samples to the window.
- **Miss:** a positive with no hit. Every outcome except hit counts as a false
  activation.
- **False activations per hour** use the whole stream's duration (0.1844 h).

### Decision rules (fixed now)

1. **Identity.** `--mode analyze` accepts a run only if all of these hold:
   - its stream is `eval` with WAV `ef9c37f1…7c44`, re-verified before the
     first window;
   - its parameter file is `2c277491…edac`;
   - its model is `f54e2f32…e1de` (host) or `d8f1bd2e…2249` (board);
   - its rows match their recorded SHA256 and the window schedule.

   On the board, the process's `Cpus_allowed_list` must equal the requested
   A72 cluster (4–7).
2. **Decisive quantities, per run:**
   - the latency distribution of the hits (median and p95, stream time);
   - misses k/200 with a Wilson 95% interval;
   - false activations as a count with the stream length, per hour with an
     exact Poisson 95% interval, by outcome.

   Reported for host fp32 and board fp16 separately.
3. **Online = offline.** The replayed decisions and states must equal the
   recorded ones in every run. A mismatch is a pipeline defect and is
   reported as such.
4. **Host vs board.**
   - A miss-rate difference is claimed only from an exact McNemar test on the
     200 paired events (p < 0.05).
   - A false-activation difference is claimed only from the exact conditional
     binomial test on the two counts (equal exposure).
   - Latency is compared per event on the events both hit. The number with
     identical latency and the range of board − host are reported. No latency
     difference is claimed from medians alone.
5. **Determinism.** The two board invocations must produce identical
   decisions. Whether their logits are bit-identical is reported. The two
   host invocations are compared the same way.
6. **Throughput, not latency.** Per run, windows/s = windows / loop wall time,
   against the required 25 windows/s (16000 / 640).
   - The board is said to **keep up with real time** only if every board
     invocation exceeds 25 windows/s.
   - Per-stage wall-time percentiles (median, p95, p99, max) are reported,
     including the share of MFCC and the inference call.
   - These are host-observed wall times of an unpaced loop. They are not
     detection latency and not acquisition-to-decision latency (Stage 4b).
7. **Descriptive only:**
   - refractory exposure;
   - latency relative to clip end;
   - false activations by filler kind and noise source;
   - per-keyword misses;
   - board − host logit distance and per-window top-1 agreement.

**Predictions (registered, not gates):**
- Host eval misses near the dev rate, inside roughly [9, 19]%, with false
  activations of the same order (single digits to low teens).
- Board fp16 decisions equal host fp32 on almost every event. Stage 2 showed
  identical top-1 on all 1000 kws01 clips, but stream windows straddle
  segment boundaries and smoothing sits near a threshold, so a few
  differences would not be surprising.
- The board keeps up with real time by a wide margin. Stage 3's A72 per-clip
  total was 2.9–3.3 ms, which predicts about 300 windows/s against the
  required 25.

### Board protocol

The board is exclusive (`pgrep -f eval` / `pgrep -f benchmark` empty) and
runs librknnrt 2.3.2 from `/usr/lib`.
- **Code:** the board copy is synced to this branch's tracked files with
  `git ls-files -z | tar czf - --null -T - .git | ssh … 'tar xzf - -C
  ~/rk3576-harness'`. That makes its `git_commit` the code that ran. It is
  re-synced to `main` after the merge.
- **Stream:** `eval_stream.wav` is copied to `artifacts/kws_stage4/`, and its
  SHA256 is checked on the board before the run. The run checks it again.
- **Run:** `scripts/kws_stage4_board.sh` runs detached under `nohup`: two
  independent invocations (a process each), the full evaluation stream once
  each.
  - Each process pins itself to the A72 cluster (cpus 4–7) with
    `os.sched_setaffinity`, then verifies the mask. Stage 3 showed every
    stage 1.4–1.8× slower on the A53 cluster.
  - The front end is single-threaded (`OPENBLAS_NUM_THREADS=1`,
    `OMP_NUM_THREADS=1`).
- **Host:** `make kws-stage4-host` (rkbase, two invocations), then
  `make kws-stage4-analyze` on the pulled board directories.

### Host provenance

- `rkbase` `sha256:ecd5df33…4a00` (the same image as Stages 2–3): stream
  build, development run, tuning, evaluation runs, analysis.
- The worktree's `.git` is not visible inside the container, so host runs
  record `git_commit` as null; this document records the commit instead.

### NOT measured

- **Energy at all three boundaries:** inference, subsystem, and whole device.
- **Microphone acquisition:** capture, ALSA buffering, and the
  acquisition-to-decision latency. Stage 4b, live audio.
- **Device-side times:** NPU execution, as in every stage.
- **Real-time-paced operation:** queueing delay when audio arrives at 16 kHz
  rather than from a file. The unpaced throughput bounds whether the pipeline
  can keep up; it does not measure the delay of a paced pipeline.
- **Duty cycling and power states.**
- **Word-onset latency:** the latency to the spoken word's own onset inside
  its clip, which the dataset does not annotate.

## Outcome

### Runs and identity

- **Host:** `make kws-stage4-host` ran in `rkbase` (`sha256:ecd5df33…4a00`)
  at 2026-10-21 20:45:30–20:45:52 UTC, after the pre-registration push. It
  ran two invocations, each over the whole stream once with online
  detection.
- **Board:** `scripts/kws_stage4_board.sh` (`074f1b10…27a0`) ran detached at
  20:46:02–20:48:05 UTC on the exclusive board (`pgrep` empty, load average
  0.15 at start).
  - The board copy was moved to commit `30f4a85` before the run. `git
    ls-files | tar` carried the tracked files. This clone's `.git` is a
    worktree pointer file, so the git metadata went over as a bundle,
    followed by `git checkout -f` onto byte-identical files.
  - Both invocations record `git_commit` `30f4a85`.
  - `git_dirty` is true. The cause is untracked files that predate this
    stage (macOS `._*` resource forks, an old `stage1_board.sh`); no tracked
    file was modified.
  - `stream_eval.py` was `8cfe0d69…`, the pre-registration version.
- **Every run passed identity (rule 1):**
  - stream `ef9c37f1…7c44`, also checked on the board with `sha256sum`
    before the run;
  - parameters `2c277491…edac`;
  - model `f54e2f32…e1de` (host) / `d8f1bd2e…2249` (board);
  - rows matching their recorded SHA256 and the 16,568-window schedule;
  - no undefined window.
- **Board placement:** both invocations requested cpus 4–7, and
  `Cpus_allowed_list` read back 4–7. `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`.
- **Board runtime:** `runtime_library` `/usr/lib/librknnrt.so`
  `d31fc19c…38e8` (2.3.2, the same as Stages 2–3).
  RKNNLite logged its NCHW→NHWC input conversion on every call, as in
  Stage 3. That conversion lies inside `inference_us`.
- **cpufreq:** both policies used the `ondemand` governor. They read 2016
  (A53) and 2208 (A72) MHz before and after each invocation. These are
  snapshots, not a trace.
- **Analysis:** `make kws-stage4-analyze` produced
  `results_kws_stage4_analysis.json` (SHA256 `780602ab…7e76`; two runs gave
  byte-identical files).
  - Its analysis-side code was extended after the outcome, as described
    under rule 3 and "Why positives were missed".
  - The run path, the detector, the matching rules, and every rule-1 to
    rule-6 quantity are unchanged. The unit tests pin the detector and the
    ledger.

### Decisive quantities (rule 2)

| | Host fp32 | Board fp16 |
|---|---|---|
| Positives hit | 158 / 200 | 158 / 200, the same events |
| Misses | 42 / 200 = 21.0% [15.9, 27.2]% | identical |
| Misses per keyword | down 3, go 4, left 3, **no 7**, off 4, on 4, right 4, stop 5, up 4, yes 4 | identical |
| False activations | 17 in 0.1844 h = 92.2/h [53.7, 147.6]/h | identical |
| — wrong class during a positive | 10: up→stop, stop→up, stop→off, off→up ×2, up→off, no→down, go→left, stop→go, go→stop | identical |
| — during a negative word | 7: one→on ×2, one→left, seven→on, eight→off, sheila→up, dog→go | identical |
| — on silence clips / noise sections | **0 / 0** | identical |
| Latency onset → decision | median **0.769 s**, p95 **1.196 s**, mean 0.804 s, range 0.419–1.512 s | identical on all 158 |
| Latency relative to clip end | median −0.232 s, p95 +0.196 s, range −0.581 to +0.512 s | identical |

- **Most decisions fire before the clip has finished playing.** The median
  hit comes 0.23 s before the clip's last sample, and the window then
  contains about 0.77 s of the clip.
- **The latency spread includes the word's position inside its clip.** The
  dataset does not annotate that position (see "One timestamp domain"), so
  part of the 0.42–1.51 s range is where each speaker said the word.
- **No false activation came from non-speech.** That covers 164 s of silence
  clips and 199.7 s of noise, including the full-scale white and pink noise.
  Every false activation happened during a spoken word: a confusable keyword
  pair (up/off/stop, go/left/no/down) or an unknown word ("one" → on/left
  three times).
  - The noise recordings are training material (see the caveats), so the
    zero is not evidence about unseen noise.

### Host vs board (rule 4)

- **Decisions:** identical sets, so identical misses (McNemar: 0 discordant
  events, p = 1), identical false activations (17 vs 17, p = 1), and
  identical latency on all 158 events both hit (board − host = 0 for each).
- **Logits** (descriptive): max |board − host| = 0.026. That is half of
  Stage 1's logits atol, though no contract was registered for stream
  windows.
  - Raw top-1 differs on 5 of 16,568 windows (99.97% agreement).
  - Smoothing over five windows and the 0.85 threshold absorbed all five.
- In stream form, the fp16 deployment reproduces the fp32 reference's
  detection behavior exactly on this stream. It extends Stage 2's
  identical-top-1 result from isolated clips to overlapping windows that
  straddle segment boundaries.

### Determinism (rule 5)

- **Board:** the two invocations produced bit-identical logits on all 16,568
  windows and identical decisions.
- **Host:** the two invocations likewise produced bit-identical logits and
  identical decisions.

### Online vs offline (rule 3): failed as written; no pipeline defect

- **Host:** the recorded decisions, states, and scores equal the replay
  exactly.
- **Board:** the strict check, which compares the recorded float64 scores
  bit for bit, **failed** on both invocations.
  - The board's online scores differ from the x86-64 replay of the same
    logits on 1,956 of 16,564 scored windows, by at most 2.2e-16. That is one
    float64 rounding step near 1.0, from the float64 softmax and mean on
    aarch64 vs x86-64.
  - Every detector state, decision time, and decision class is identical, so
    the outcome of rule 3's intent (the replay reproduces the deployed
    decisions) holds.
  - The rule should have compared states and decisions, not raw float
    scores, across architectures.
  - The analysis now reports both the strict flag and the breakdown
    (`online_vs_offline`).
  - A score within 2.2e-16 of the threshold could in principle flip a
    decision across architectures. No score came that close.

### Why positives were missed (post hoc, descriptive)

These quantities were added to the analysis after the outcome was seen. They
were not registered, and no parameter follows from them.

- **Model accuracy on these positives:** for each positive, take the one
  window whose end is nearest the clip's end, offset ≤ 20 ms. That window is
  the streaming analogue of Stage 2's isolated-clip call.
  - Its raw top-1 is correct on **182 / 200 = 91.0%** [86.2, 94.2]%, in line
    with Stage 2's 919/1000 on kws01.
  - The detector's 158 hits sit **24 events below** the model's 182.
- **Causes of the 42 misses** (mutually exclusive, in this order):
  - **wrong_class_fired, 10:** another keyword fired during the event, and
    the 2 s refractory then covered the rest of it.
  - **refractory, 1:** the true class reached ≥ 0.85 only while the
    detector was refractory from the previous word's decision.
  - **below_threshold, 31:** the true class's smoothed score never reached
    0.85.
    - 21 of them peaked between 0.5 and 0.85 (median 0.71, highest 0.847).
    - In 26 of the 42 misses the aligned window's top-1 was correct.
- **Refractory exposure** (registered, descriptive): 108 of 200 positives
  were exposed, 89 hits and 19 misses. Only one miss was actually blocked,
  so the dense spacing caveat cost little at this operating point.
- **Interpretation, not tested:** most of the detection stage's loss is the
  0.85 threshold on a 5-window mean, which trims correct but less confident
  clips. The rest is confusable keyword pairs firing first. A lower
  threshold would trade misses for false activations, as the dev grid shows
  (threshold 0.7: 22 misses, 17 false activations on dev). Choosing it now
  would mean tuning on evaluation data, which this stage does not do.

### Wall-clock cost and throughput (rule 6, not latency)

Host-observed wall time per window. These stage times are not part of
detection latency. Board pass values are given as invocation / repeat.

| Stage | Board median (µs) | Board p99 (µs) | Board max (µs) |
|---|---|---|---|
| `read_us` (640 samples from the file) | 56 / 48 | 100 / 93 | 149 / 155 |
| `ring_us` (push + window copy) | 50 / 50 | 78 / 77 | 114 / 121 |
| `preprocess_us` (x / max(x)) | 284 / 281 | 330 / 329 | 362 / 469 |
| `mfcc_us` | **1517 / 1505** | 1623 / 1621 | 1789 / 1976 |
| `inference_us` (synchronous call) | **1339 / 1329** | 1912 / 1891 | **68,797 / 66,382** |
| `postprocess_us` (float64 softmax + detector) | 339 / 338 | 392 / 390 | 444 / 657 |
| `total_us` | **3602 / 3567** | 4177 / 4140 | 70,977 / 68,488 |

- **The board keeps up with real time by 11×.** Loop throughput was
  **274.2 and 277.0 windows/s** against the required 25 (16000 / 640). The
  11.1 minutes of stream took 60.4 and 59.8 s. The criterion (every board
  invocation > 25 windows/s) is met.
  - The prediction was about 300 windows/s. The shortfall is mostly the new
    per-window stages: ring copy, softmax, and the detector, about 0.4 ms
    together.
- **Stage split:**
  - MFCC is still the largest stage (42% of the median window).
  - The inference call follows (37%).
  - The CPU front end, from read through preprocess and MFCC, takes 1.9 ms
    of 3.6 ms.
  - Stage 3's A72 split had MFCC at 1373–1531 µs and the call at 1140–1299
    µs. Stage 4's call median, 1329–1339 µs, lies above Stage 3's range;
    this is not explained, and is noted as Stage 3 noted its own call median.
- **Rare long calls:** 3 and 4 windows took longer than one hop (40 ms).
  - All of the excess was inside `inference_us` (38–69 ms).
  - They fell at nearly the same stream positions in both invocations
    (windows 668, 6381/6388, 13253/13260), like Stage 2's deterministic
    ~36 ms outlier. The cause is not identified.
  - In a paced pipeline, such a window would be absorbed by the 2 s ring
    (32,000 samples) and the 11× margin. That claim is unmeasured until
    Stage 4b paces real audio.
- **Host:** 1608–1716 windows/s in the Docker VM. This says nothing about
  the RK3576.

### Predictions vs outcome

| Registered prediction | Outcome |
|---|---|
| Host eval misses near dev, about [9, 19]% | **Missed:** 21.0% [15.9, 27.2]% |
| False activations of the same order as dev (single digits to low teens) | **Missed:** 17 (dev 8) |
| Board = host on almost every event, a few differences possible | **Exceeded:** identical on every event and decision |
| Board keeps up by a wide margin, about 300 windows/s | **Held:** 274–277 windows/s, 11× real time |

### Provenance

| Item | Value |
|---|---|
| Pre-registration commit | `30f4a85` (pushed before any evaluation run) |
| Evaluation stream WAV / PCM / manifest | `ef9c37f1…7c44` / `edeb8e04…aad` / `13cb2d0d…f5cb` |
| `streams.json` | `1bb7b005…7e42` |
| Frozen parameters | `2c277491…edac` (dev grid `f618859a…6988`) |
| Models | ORT logits ONNX `f54e2f32…e1de`; board fp16 logits RKNN `d8f1bd2e…2249` |
| Runtime library (board) | `/usr/lib/librknnrt.so` `d31fc19c…38e8` (2.3.2) |
| Feature extractor | `mfcc.py` `2c046c54…b889` (Stage 3) |
| Run-path script | `stream_eval.py` `8cfe0d69…` (host and board) |
| Board script | `kws_stage4_board.sh` `074f1b10…27a0` |
| Images | `rkbase` `sha256:ecd5df33…4a00` |

Raw rows, run records, and the analysis JSON stay out of git (`results_kws*`,
`results_board_kws*`). The stream WAVs are regenerated byte-identically by
`make kws-stage4-streams`.

### What this does not show

- **Energy:** NOT measured at any of the three boundaries.
- **Microphone acquisition and acquisition-to-decision latency:** NOT
  measured (Stage 4b). Playback here is unpaced, from a file.
- **Device-side times:** NOT measured. `inference_us` is synchronous call
  wall time.
- **A product operating point:** the false-activation resolution is 5.4/h
  per event on 0.18 h of stream, and the noise is training material. The
  frozen parameters suit this stream's density (word onsets about 2 s
  apart). Nothing here bounds false activations at the ≲ 1/h rates a
  deployed wake word needs.
- **Latency to the spoken word's onset:** NOT measured. The dataset does not
  annotate where the word sits inside its clip.
