# Design: wake-word / keyword-spotting first vertical slice (issue #3)

Issue #3 proposes a portable experimental platform for low-power audio
inference: streaming wake-word pipelines, CPU/DSP/NPU comparisons, three
energy boundaries, duty cycling, and a second MCU target. That is a research
direction, not a PR. This document cuts it down to its **first vertical
slice** and keeps everything else on a staged roadmap. Each stage has one
decisive measurement.

The slice reuses this repository's existing discipline unchanged: pinned
containers, a stored deterministic input, an fp32 reference, a tolerance that
is justified and fixed before any board call, `scripts/benchmark.py` timing
with raw JSONL evidence, stdlib recomputation, and explicit `NOT measured`
entries.

## Mapping the proposal onto this repository

| Proposal element | This slice | Where it goes later |
|---|---|---|
| Streaming wake-word workload | **Model-only** keyword spotting: one stored feature tensor, synchronous calls | Stages 3–4 |
| Standardized workload | MLPerf Tiny KWS reference model (DS-CNN, Speech Commands v2), pinned by commit + SHA256 | — |
| Fixed corpus (positives, negatives, silence, noise) | One upstream sample; no corpus | Stage 2 (fixed corpus), Stage 4 (concatenated stream) |
| Detection accuracy / misses / false activations | Not measured; one top-1 label only | Stages 2 and 4 |
| End-to-end and per-stage latency | `benchmark.py` stages (copy, inference call, argmax), host-observed | Stage 3 adds the feature-extraction stage |
| CPU/NPU activity, memory | NOT measured (compiler-reported memory only) | Stage 3 |
| Energy (3 boundaries) | **All three NOT measured** | Stage 5 |
| Duty cycling, power states | Out of scope | Stage 6 |
| Second low-power target | Out of scope | Stage 7 |
| Structured results, trace IDs | Existing summary schema 1.2 (trace/span IDs already present) | Stage 8 (OpenTelemetry export) |

## The slice

**Workload:** the MLPerf Tiny keyword-spotting reference model, run as a
deterministic, non-streaming inference through the existing pathway: stored
input → ONNX → ORT host reference → RKNN conversion → board benchmark. This
is the same pathway `scripts/prepare_resnet50.py` set up for ResNet50.

### Model and dataset identity

| Item | Pin |
|---|---|
| Benchmark | mlcommons/tiny, tag **v1.1**, commit `360bf095d4620057cbda8c73a507b2a61341c669`. The trained models have been unchanged since `bceb91c` (2021-12-13). |
| Model | DS-CNN, `benchmark/training/keyword_spotting/trained_models/kws_ref_model/` (floating-point TensorFlow SavedModel; upstream reports ~92% top-1 on the Speech Commands v2 test set) |
| `saved_model.pb` | 819,446 B, SHA256 `80665dd19eeb03d1152fdc098b5635261731b23478d09f6ff2166da799f98138` |
| `variables.data-00000-of-00001` | 321,307 B, SHA256 `5ebfddd34e85a2d35e87e27a8a803353534019bb460907b16db5fa72d757e8c5` |
| `variables.index` | 9,326 B, SHA256 `3f21dd9ea6736e20e70c5ed2f40ed9d8a7d12b98316ac0e4ab8f4eb7e303d738` |
| `kws_ref_model.tflite` (int8) | 53,936 B, SHA256 `aeea436800704fce17b17292e4412630ad856e9d777c044c64ef748a880bd0ae`; MD5 matches upstream's `kws_ref_model.md5`. Used only for the input's quantization parameters and an upstream top-1 cross-check. |
| Input sample | `benchmark/reference_submissions/keyword_spotting/kws/kws_input_data.cc`, 2,449 B, SHA256 `86677d920aaeef0f48c472305d3fe0bad7466d69780f0978fa40fc7cbb06f676` |
| Dataset | Google Speech Commands v2, as defined by MLPerf Tiny (12 classes: down, go, left, no, off, on, right, stop, up, yes, silence, unknown; MFCC 49 frames × 10 coefficients, 30 ms window / 20 ms stride, 40 mel bins over 20–4000 Hz). The slice does not fetch the dataset. |

All five files are fetched from `raw.githubusercontent.com` at the pinned
commit by `make kws`. `scripts/prepare_kws.py` refuses any file whose SHA256
differs from the pin. No fallback source was needed: nothing was behind an
auth wall or a dead link.

### Why the SavedModel, not `kws_ref_model_float32.tflite`

Upstream also ships `kws_ref_model_float32.tflite` (43,392 B, SHA256
`e5004c6f1012246e33fa068d8488325538e0444073cd361f5a7edb40c73f12d2`). **Despite
its name, it is not an fp32 model.** All five standard-conv weight tensors are
stored as int8 with per-tensor scales (dynamic-range quantization). TFLite's
hybrid kernels also quantize activations at run time. The first attempt used
this file: tf2onnx turned the int8 weights into `DequantizeLinear` + fp32
Conv, and ONNX Runtime disagreed with TFLite by 1.26e-5. On the low-probability
classes that is a factor of ~2 in probability, so the two runtimes were
computing different functions; this was not rounding. The SavedModel holds
the true fp32 weights. ORT on its ONNX export agrees with TensorFlow to
1.5e-10 (see below). We record the finding here and do not use the file.

### Input choice: upstream sample, not a dataset clip or synthetic tensor

The stored input is the reference submission's single `g_kws_inputs[0]`, an
int8 MFCC tensor, dequantized with the int8 model's input parameters
(scale 0.5847029, zero point 83). The result is stored as an NCHW float32
tensor `(1, 1, 49, 10)`.

- **Not a Speech Commands clip:** the dataset is distributed as a single
  2.3 GB tarball, so extracting one clip means downloading all of it.
  Turning that clip into features would also require replicating
  `get_dataset.py`'s TensorFlow MFCC pipeline exactly. That pipeline is a
  separate correctness surface, deferred to Stage 3.
- **Not synthetic:** a seeded random tensor is outside the feature
  distribution the model was trained on, so it would yield an arbitrary
  class and a meaningless top-1 check. The upstream sample is real feature
  data, already in the model's exact feature space and pinned by commit.
- **What is not known:** upstream does not document which clip the sample
  came from or its ground-truth label. Both the upstream int8 model (output
  saturated at 127) and the fp32 SavedModel classify it as **"on"**. No
  accuracy claim follows from one sample.

### Pathway and containers

```
make kws-build     rkbase-kws      (Dockerfile.kws: TF 2.15.1, tf2onnx 1.16.1, protobuf 3.20.3)
make kws           curl pinned sources -> artifacts/kws_src/
                   rkbase-kws      prepare_kws.py --stage export     -> kws_input.npy, kws_tf_output.npy,
                                                                        kws_ref_model.onnx, kws_export.json
                   rkbase-convert  prepare_kws.py --stage reference  -> kws_reference.npy,
                                                                        kws_tolerance_justification.json
                   rkbase-convert  convert_rknn.py (unchanged)       -> kws_rk3576.rknn
make kws-host      rkbase          benchmark.py --backend ort         -> results_kws_host/
board              benchmark.py --backend rknn --tolerance-basis artifacts/kws_tolerance_justification.json
```

A separate export image is needed because tf2onnx 1.16.1 pins protobuf 3.20,
which conflicts with the 4.25.4 pin in `requirements.txt`. The ONNX export
uses opset 13, a static batch of 1, and `--inputs-as-nchw`. tf2onnx numbers
its generated names from a counter that varies between runs, even with
`PYTHONHASHSEED` fixed. `canonical_names()` therefore renumbers those names
in graph order; values and topology are untouched. After that, the ONNX file,
input, TensorFlow output, reference, and justification regenerate
byte-identically (verified by two full rebuilds). The RKNN export does not
(see `docs/results-multicontext-resnet50.md`).

### Correctness contract

The fp16-emulation NumPy oracle (`reference_oracle.py`) is specific to the
small CNN, so this slice follows the ResNet50 precedent
(`scripts/simulator_tolerance.py`, now shared by both workloads):

| Element | Rule |
|---|---|
| Reference | ONNX Runtime 1.19.2 CPU, single-threaded, fp32 (`benchmark.OrtBackend`) |
| Conversion fidelity | ORT on the ONNX vs **TensorFlow on the SavedModel**: two independent fp32 implementations must agree within the ORT host tolerance (atol = rtol = 1e-5) and on top-1. This justifies `ort_atol`/`ort_rtol`. |
| RKNN tolerance scale | rk3576 simulator with the same build config as `convert_rknn.py`; atol = 4× its max deviation, rounded up to one significant figure; rtol = 0; atol ≤ 25% of peak \|reference\| |
| Semantic check | simulator and board top-1 must match the reference |
| Always enforced | finite outputs, matching element count |

The tolerance (atol = 3e-4, rtol = 0) was fixed by `make kws` **before** any
board call. `benchmark.py --tolerance-basis` embeds the justification in
the summary and refuses an rknn run whose enforced atol/rtol differ from it.

**Known weakness, visible before the board run:** the model ends in softmax
and this input saturates it (peak 0.99995). Nine of the twelve outputs are
below 1e-6, far under any fp16-scale atol. In practice the numeric check
constrains only the peak and the two runner-up classes. The board run then
exposed a sharper problem with the output itself. The contract design is
revisited in Stage 1, never by widening this tolerance.

**Stage 1 contract (done, `docs/results-kws-stage1.md`).** Stage 1 kept the
Stage 0 tolerance as failed and pre-registered two new contracts before its
board run.
- **Contract L (decisive):** compares at the logits level, with the softmax
  removed from the model (`prepare_kws.py --stage logits`) and evaluated
  host-side in float64.
  - The tolerance scale is max(simulator deviation, fp16 output rounding
    floor), giving atol = 0.05 and rtol = 0.
  - Every reference logit exceeds atol, so the check constrains all 12
    outputs.
  - L implies a 10.5% relative bound on every host-softmax probability.
- **Contract P:** an analytic fp16 output model for the softmax variant,
  |out − p| ≤ max(2⁻¹⁴, ulp₁₆(p)). It is a retrodiction on this input.
- **Board outcome:** L passed (1.09e-2 deterministic, host-softmax
  probabilities within 1.7% relative), and P holds.

**Stage 2 (done, `docs/results-kws-stage2.md`).** Both contracts were
applied per clip to the 1000-clip kws01 corpus, before its board run.
- **Contract L:** Stage 1's derivation applied per clip. It **passed** on
  all 1000 clips and every call, at worst 0.57 of atol_i.
- **Contract P failed** its first independent test: 349/1000 clips.
  - P bounds the output representation only, so it omits the upstream fp16
    logit error.
  - Its Stage 1 pass came from a saturated input.
  - The 2⁻¹⁴ floor turned out to be specific to saturated clips; the others
    emit fp16 subnormals.
- **Accuracy:** host fp32 and board fp16 classify every clip identically,
  at 91.9%.

**Stage 3 (done, `docs/results-kws-stage3.md`).** Feature extraction moved
onto the board, from 100 pinned kws01 WAVs (a seeded subset).
- **Extractor:** `scripts/mfcc.py` reproduces the TF MFCC graph in NumPy
  alone, in float64, so the board needs no new package.
- **Contract F:** atol 0.002, derived before any subset data from TF's own
  float32-vs-float64 error on the 900 other clips. It was **passed** on
  every clip and extraction (worst 0.07 atol), and it rejects three
  plausible wrong front ends.
- **Contract L:** passed on the board-extracted features.
- **Latency split:** MFCC takes longer than the inference call at every CPU
  placement. The CPU front end is ~60% of per-clip wall time, and every
  stage is 1.4–1.8× slower on the A53 cluster.

**Stage 4 (done, `docs/results-kws-stage4.md`).** Stage 4 is the first
streaming stage: a file-fed ring buffer, a 1 s window every 40 ms, Stage 3's
front end and model, and a detector (5-window mean, threshold 0.85, 2 s
refractory).
- **Timestamp domain:** detection latency is defined only on the stream's
  sample clock. Wall-clock stage times are kept separate.
- **Streams:** two disjoint 663.7 s streams were built from the pinned
  Speech Commands archives. The parameters were tuned on the development
  stream and frozen before the evaluation stream was run.
- **Host vs board:** host fp32 and board fp16 agreed decision for decision.
- **Accuracy:** 21% of positives were missed, against 13.5% on the
  development stream. The aligned-window model accuracy was 91%, so most of
  that loss is in the detection stage. No false activation came from
  silence or noise.
- **Throughput:** the board kept up with real time by 11×.

**Stage 4b (live microphone acquisition; digital injection and wired
digital loopback done, acoustic attempted and limited;
`docs/results-kws-stage4b.md`).** The file is replaced by the board's ES8388
microphone.
- **Acquisition boundary:** the
  [edge-audio](https://github.com/jasoneplumb/edge-audio) component, a git
  submodule pinned by SHA.
  - This repository adds an ALSA adapter and a paced-file adapter
    (`capture/ea_capture.c`).
  - Both are built in an arm64 container, because the board has no CMake or
    ALSA headers.
- **Two declared clocks:** the capture sample clock and `CLOCK_MONOTONIC`,
  joined once per 20 ms block.
- **Integrity:** an hour of microphone capture lost no sample. The capture
  clock ran 37 ppm fast.
- **Ambient:** the frozen detector made no decision in 30 minutes. The room
  stayed at the noise floor throughout, so the microphone's acoustic
  response is still unestablished.
- **Digital injection:** the evaluation stream, released in real time
  through the same path, reproduced Stage 4's logits bit for bit.
- **Acquisition-to-decision latency:** median 3.9 ms; 13 ms when the
  `ondemand` governor clocks the A72 cluster down; rare stalls up to 414 ms
  absorbed without loss.
- **Played-back reference, wired digital loopback** (SAI1 playback looped
  into capture inside the SoC; not acoustic): the delivered audio was
  identical to the reference. The ledger differed from Stage 4 only through
  the window-grid phase, and not significantly.
- **Played-back reference, acoustic:** four operator attempts, none accepted
  by the registered alignment rule. They exposed the boot-default headset
  routing, WirePlumber mixer rewrites, a latching SAI loopback switch, and
  the reSpeaker XVF3800's non-transparent processing.

## Out of scope for this slice (issue stubs to file later)

Each item is a separate issue when its stage starts. None is started here.

1. **feat(audio): live audio acquisition from a microphone on the ROCK 4D.**
   ALSA capture, device/rate/format provenance, capture timestamp domain.
   Done in Stage 4b through edge-audio; played back through the wired
   digital loopback; the acoustic comparison was attempted and is limited.
2. **feat(audio): streaming ring-buffer pipeline with sliding-window
   inference.** Window/hop configuration, detection post-processing
   (smoothing, threshold, refractory period), per-stage timestamps. Done in
   Stage 4 with deterministic playback.
3. **feat(power): energy measurement backend.** Instrumentation choice per
   boundary (see below), sampling rate, synchronization with request
   timestamps.
4. **feat(power): duty cycling and power-state transitions.** Idle-state
   residency and wake-up latency. Done in Stage 6 as burst evaluation with
   capture always on: residency and latency measured, energy deferred for
   want of an instrument. The energy half is now done too, in issue #60
   (`docs/results-kws-stage6-energy.md`), once #56 adopted automated FNB58
   logging: batching saves at most 38.3 mW at boundary 3, ~13% of the
   pipeline's own +0.2878 W over idle, with only the 1 s ALSA-period arm
   resolved. Boundaries 1 and 2 stay NOT measured.
5. **feat(target): second low-power target (MCU or dedicated audio
   processor).** Portability of the experiment specification and an
   energy comparison.
6. **feat(obs): OpenTelemetry export of traces/metrics.** The summary
   already carries `trace_id`/`span_id`. This item is the export path and
   the collector. **Done for traces (Stage 8, #90/#91):** exact OTLP/JSON
   export with a verifier, written to files; by choice no collector runs,
   and metrics and logs are not exported.

### Energy measurement boundaries: all NOT measured

| Boundary (issue #3) | Status in this slice | What it would need |
|---|---|---|
| 1. Inference energy (model execution only) | **NOT measured** | NPU-rail current sensing synchronized to device-side execution timestamps. Neither is available: no rail sensing, and no device timestamps (G0). |
| 2. Subsystem energy (acquisition, preprocessing, memory, inference) | **NOT measured** | Per-rail sensing of the SoC, DDR, and audio codec; acquisition is out of scope anyway |
| 3. Whole-device energy | **NOT measured** | An inline USB-C/DC power meter on the board supply, logged against the run's wall-clock window |

No energy figure, estimate, or proxy is reported anywhere in this slice.

## Roadmap toward the streaming pipeline

| Stage | Scope | Decisive measurement |
|---|---|---|
| **0 (done, #26)** | Model-only DS-CNN through the existing pathway, one stored input | Board inference-call wall-time distribution (3 runs + 1 repeat invocation) and the output checked against the contract fixed beforehand |
| **1 (done)** | Correctness contract that fits the NPU's fp16 output (from the Stage 0 finding): logits-level comparison (softmax removed or evaluated host-side) and/or an analytically derived fp16 floor, **fixed before its board run** | Board output within the new contract on the stored input; documented fp16 behavior of the output stage (min-normal floor, near-1.0 resolution). **Result:** logits contract passed (1.09e-2 vs atol 0.05, all 1200 samples). The floor applies to all 11 sub-normal classes, and the peak lands one step below 1.0. Without softmax the call is ~150–190 µs faster (host-observed). See `docs/results-kws-stage1.md` |
| **2 (done)** | Fixed corpus: MLPerf Tiny's `kws01` test-file list (Speech Commands v2 test split), features generated once, SHA256-pinned; fp32 and i8 RKNN variants. Correctness uses Stage 1's contract L per clip; contract P gets its first independent test | Top-1 accuracy, host fp32 vs board, on the identical corpus, with a binomial confidence interval; per-class confusion. **Result:** host fp32 and board fp16 both 919/1000 (Wilson 95% [90.0, 93.4]%), identical top-1 on every clip; board int8 914/1000 [89.5, 93.0]%, 993/1000 agreement, not different from host (exact McNemar p = 0.0625). Contract L passed on all 1000 clips; contract P failed its independent test (349/1000 clips), because it omits the upstream fp16 logit error. See `docs/results-kws-stage2.md` |
| **3 (done)** | On-board feature extraction (MFCC from pinned WAV clips) as a timed stage | Per-stage latency split (feature extraction vs inference call); features equivalent to the TensorFlow pipeline within a justified tolerance. **Result:** a NumPy-only MFCC (`scripts/mfcc.py`) met contract F (atol 0.002, from TF's own float32 error) on 100/100 held-out clips, worst 0.07 atol, on host and board; contract L passed on all 1800 board calls. MFCC pass medians were 1373–1531 µs on A72 and 2488–2550 µs on A53, against inference-call medians of 1140–1299 and 2103–2199 µs: feature extraction is the largest stage. See `docs/results-kws-stage3.md` |
| **4 (done)** | Deterministic-playback streaming pipeline: file-fed ring buffer, sliding window, detection logic; corpus concatenated from positives, negatives, silence, and noise | Detection latency distribution (event onset → decision, one defined timestamp domain), missed detections, false activations per hour. **Result:** on a pinned 663.7 s evaluation stream (200 positives, 100 negatives, silence, noise; parameters frozen on a disjoint development stream), host fp32 and board fp16 made identical decisions: 42/200 misses (21.0%, Wilson [15.9, 27.2]%), 17 false activations (92/h, Poisson [54, 148]/h; none on silence or noise), latency median 0.769 s and p95 1.196 s on the stream's sample clock. The board ran at 274–277 windows/s against 25 required. See `docs/results-kws-stage4.md` |
| **4b (done: digital injection and wired digital loopback; acoustic attempted, limited)** | Live microphone acquisition replacing playback (stub 1), through the edge-audio ingest boundary (submodule, pinned) with an ALSA adapter | Acquisition-to-decision latency, and the difference from Stage 4 on a played-back reference signal. **Result:** 1 h of microphone capture with 0 samples lost (capture clock +37 ppm vs `CLOCK_MONOTONIC`); 0 decisions in 30 min of ambient audio, which stayed at the noise floor. The evaluation stream injected in real time through the same path reproduced Stage 4's logits bit for bit, so its decisions were identical. Acquisition-to-decision latency: median 3.86 ms, p95 13 ms (the `ondemand` governor's 408 MHz mode), max 414 ms from rare long inference calls, without loss. Per hit, the live path shifts detection by −16 to +11 ms against Stage 4's sample clock. **Played back through the SAI1 wired digital loopback** (one clock domain, not acoustic): alignment accepted at 0 ppm, delivered audio identical to the reference on every sample; misses 36/200 vs 42 (McNemar p = 0.070), false activations 12 vs 17 (p = 0.46), both-hit latency +18.19 ms median, exactly the window-grid phase. **Acoustic:** four operator attempts, none accepted by the registered alignment rule (the microphone heard a loudspeaker once, at −24 dBFS). See `docs/results-kws-stage4b.md` |
| **5 (done)** | Energy instrumentation, boundary 3 first (stub 3) | Whole-device energy per hour of continuous listening and per inference window, labeled with its boundary; boundaries 1–2 stay NOT measured until hardware supports them. **Result:** three ~30 min windows at the board's DC input (inline DROK tester read by eye at board-logged marks; the meter exposes only a 1 mAh charge accumulator, so energy is DERIVED — pre-registration Addendum 1, committed before any measured window). Idle 2.978 ± 0.048 W; continuous listening 3.270 ± 0.064 W = 3.27 ± 0.06 Wh per hour of listening, 130.8 ± 2.6 mJ per 40 ms window (from average power, not per-inference); pipeline increment E2−E3 = +0.304 ± 0.116 W, resolved; audio-daemon increment E3−E1 not resolved (−0.013 ± 0.100 W — at boot default no user session runs the daemons). P1–P3 all passed. Boundaries 1–2 remain NOT measured. See `docs/results-kws-stage5.md` |
| **6 (done; energy re-measured in #60)** | Duty cycling (stub 4) by burst evaluation with capture always on: compute bursts (`--burst-ms`) and long ALSA periods, against a continuous baseline and an idle reference | Power-state residency (OS counters) and sample-to-decision latency across batching settings. Energy was deferred in Stage 6 itself: Stage 5's instrument resolves ±0.12 W against a 0.30 W pipeline increment. It was re-measured in #60 after #56 adopted automated FNB58 logging — see the end of this row. **Result:** twelve 600 s runs in two seeded passes, all loss-free; decisions invariant (149,760 windows recomputed offline with bit-identical logits). A72 busy share (0.043–0.047) and `cpu-sleep` share (0.949–0.954) did not move in any arm, because the cores already reached the deepest exposed idle state between 40 ms hops. Wakeups fell: A72 idle entries 409–461/s continuous → 176–213/s with a 1 s ALSA period (idle reference 157–191/s); interrupts 893 → 535–547/s. NPU runtime-PM active share 0.993 → 0.915–0.942 with 1 s batches. Median sample-to-decision latency 4.0 ms continuous → 94.5 (C200), 126 (B200), 579 (C1000), 593–598 ms (B1000). P1–P8 passed. W1 failed: the NPU occasionally suspends even at short gaps. W2 passed: a call that wakes it costs ~3 ms more. See `docs/results-kws-stage6.md`. **Energy (issue #60, `docs/results-kws-stage6-energy.md`):** twelve valid 600 s windows, six arms × two passes, one boot, one continuous FNB58 capture. Batching changes whole-device average power by **at most 0.0383 W**; only C1000 resolves (3.2696 ± 0.0018 W against the unbatched 3.3079 ± 0.0017 W), so duty cycling returns ~13% of the pipeline's own +0.2878 W over idle. The limiting term is **session repeatability, not the instrument** — the summed per-window budget on a difference is 3.2–3.4 mW but `u_repeat` is 27.3 mW — so the registered floor is `max(u_a + u_b, u_repeat)`. P1–P5 passed; P6 failed (an ordering inversion 2.8× below that floor → #66) and P7 failed (Stage 6's P8 short by 0.0031 in one pass, anticipated and disclosed). Boundaries 1 and 2 stay NOT measured and nothing is attributed to a subsystem. Drift follow-up: #67 |
| 7 | Second low-power target (stub 5) | The same experiment specification run unchanged on both targets; accuracy, latency, and energy per boundary compared |
| **8 (done)** | OpenTelemetry export (stub 6): `live_eval` records exact stage instants and a declared monotonic→epoch offset (#90); `scripts/otel_export.py` exports OTLP/JSON traces and verifies them (#91) | Traces reconstruct per-request stage timelines that match the JSONL evidence exactly. **Result:** one board run (digital injection of the evaluation stream, 16,568 windows, 0 capture events, 175 decisions as Stage 4): **16,568/16,568 windows reconstructed exactly** from 99,408 spans, every span's epoch time = monotonic + the declared offset (±159 ns), re-export byte-identical. Traces only; no collector; energy NOT measured. See `docs/results-kws-stage8-otel.md` |

Stages 1–3 stay inside the current harness shape: a stored input, synchronous
calls, `benchmark.py`. Stage 4 is the first that needs a new runtime
component, the streaming loop. Stage 4 also starts the proposal's primary
unit of experimentation, the complete pipeline.
