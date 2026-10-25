# Design: workload research suite (issue #37)

Issue #37 integrates an external proposal for a staged set of RK3576
inference workloads. This document is the **roadmap**: which workloads, in what
order, behind which gates, and what each one must prove before a number is
believed. **No measurements are claimed here.** Everything not already in this
repository's evidence is `NOT measured`.

The roadmap reuses the repository's existing discipline unchanged (pinned
containers, stored inputs, a reference, a tolerance fixed before any board
call, raw JSONL evidence, stdlib recomputation). The rules that already live in
[`CLAUDE.md`](../CLAUDE.md) are linked, not restated.

## Provenance of the proposal

| Item | Value |
|---|---|
| File | `rk3576-inference-research-suite-v1.zip` |
| Dated / received | 2026-10-22 / 2026-10-25 |
| SHA256 | `68391835b234ec0988ba744335b9d5f4626e81b0763a98c2850defae24612a7d` |
| Contents | `README.md`, `docs/01-research-plan.md`, `docs/02-adapter-contract.md`, `docs/03-review-log.md`, `research_suite/{__init__.py,catalog.json,suite.py}`, `tests/test_suite.py` |
| Claims | Roadmap, catalog, adapter contract, a small audit script. No board execution, conversion, dataset download, energy or multi-output adapter was performed by its author (its own review log says so). |

The zip was read as untrusted data. Its code and tests were not run and are not
in this repository. What was adopted is the planning content, rewritten here,
and the audit's structural checks, folded into `scripts/recompute_summary.py`
(see [Verifier checks](#verifier-checks-added-with-this-roadmap)).

## Phase gates

Each phase starts only when the previous gate is met. A phase that fails its
gate produces a finding, not a relaxed gate.

| Phase | Scope | Gate to leave the phase |
|---|---|---|
| **P0** | Preserve the baseline: G1–G6, board gates B1–B3 ([`board-checklist.md`](board-checklist.md)), `make verify`, existing ResNet50 and KWS evidence | No regression in any existing gate; `make verify` passes on every evidence directory |
| **P1** | MobileNetV2 classification (#38) | Golden-tensor contract with a simulator-derived tolerance; top-1 with a confidence interval on a fixed 1,000-image ImageNetV2 subset, calibrated on disjoint images; fp16 and int8 through board results. fp16 vs int8 is compared only at matched accuracy and batch |
| **P2** | YOLO11 n / s / m detection | Multi-output backend path from #14 exists first. Decoded boxes validated against a matched reference with mAP and IoU. Candidates are re-picked then: the zoo's HEAD also lists `yolo26` |
| **P3** | YAMNet audio | Feature equivalence and label match on recorded clips (no microphone). Belongs with the audio track (#3) and can reuse the MFCC front-end findings of KWS Stage 3 |
| **P4** | DeepLabV3 / MobileSAM segmentation | Exact variant pinned. Mask IoU on pinned fixtures. MobileSAM stages (encoder, prompt decoder) timed separately |
| **P5** | Whisper | Exact variant, tokenizer and decoding parameters pinned. WER on a pinned corpus. Time to first token, tokens/s, encoder and decoder timed separately |

P0 maps onto the existing gates as follows.

| P0 item | Existing mechanism |
|---|---|
| Environment builds | G1, `make build` |
| Model and reference reproducible | G2–G3, `make model`, `make oracle` |
| Three independent timing runs | G4, now machine-checked by `--min-repeats` (default 3) |
| Provenance, coverage, uncertainty | G5, summary schema and [`methodology.md`](methodology.md) |
| Repository and visibility | G6 |
| Board bring-up | B1–B3 |
| Evidence integrity | `make verify`, `make evidence` |

## Workload table

Built from the proposal's `catalog.json`, with statuses corrected against the
upstream repository. At `rknn_model_zoo` commit
`837db8e992815ff8647eadb709f07067f4bc3a71` (the commit already pinned for
ResNet50, #17), the `mobilenet`, `yolo11`, `yamnet`, `deeplabv3`, `mobilesam`
and `whisper` examples all list RK3576 under "Current Support Platform". The
proposal's `support_unverified` label for DeepLabV3 and Whisper is therefore
out of date. What stays open is **the exact variant** (DeepLabV3 vs V3+, which
Whisper size).

| Order | Workload | Class | Precision | Primary question | Status | Open question |
|---|---|---|---|---|---|---|
| 0 | ResNet50 | classification | fp16, int8 | compute saturation, multicontext scaling | **existing path** (#17, `scripts/prepare_resnet50.py`) | none; its hashes and tolerance stay the source of truth |
| 1 | MobileNetV2 | classification | fp16, int8 | minimal classification baseline, precision overhead | listed for RK3576; scheduled as #38 | input shape and preprocessing to be read from the pinned model |
| 2 | YOLO11n | detection | int8, fp16 | CPU post-processing share, end-to-end latency | listed for RK3576; **blocked on multi-output backend** (#14) | output representation, decoder, NMS and thresholds |
| 3 | YOLO11s | detection | int8, fp16 | model-size saturation curve | as YOLO11n | same dataset, resolution and decode as n |
| 4 | YOLO11m | detection | int8, fp16 | thermal and memory pressure at larger size | as YOLO11n | same dataset, resolution and decode as n |
| 5 | YAMNet | audio classification | fp16, int8 | feature extraction vs NPU time | listed for RK3576; sits with #3 | sample rate, frames, feature transform, labels |
| 6 | DeepLabV3 | segmentation | fp16, int8 | activation memory, output size | listed for RK3576 | **exact variant** (DeepLabV3 vs V3+) |
| 7 | MobileSAM | segmentation | fp16 | multi-stage pipeline, buffer reuse | listed for RK3576; blocked on multi-output backend | prompt fixtures, mask IoU |
| 8 | Whisper | speech recognition | fp16 | autoregressive decoding, CPU/NPU split | listed for RK3576 | **exact variant** (size), tokenizer, decoding |

"Listed for RK3576" is a statement about the upstream example's README at the
pinned commit, not about anything run here. Every row except ResNet50 is
`NOT measured`.

## Adapter contract

A **task adapter** wraps a workload. It sits on top of the backend lifecycle
proposed in #14 (initialize → prepare → submit → wait → collect → close) and
does not replace it:

| Layer | Owns |
|---|---|
| Backend (#14) | submission, clocks, capability negotiation, returning outputs |
| Task adapter (this document) | preprocessing, decoding, task metric |

Adapter operations:

```
prepare(raw, config)               -> contiguous typed input(s)
infer(backend, inputs)             -> complete, ordered outputs (with shapes)
decode(outputs, config)            -> typed prediction
validate(prediction, reference, m) -> accuracy result
```

Requirements beyond what `scripts/benchmark.py` does today:

- **Return every output tensor, in order, with its shape. Selecting
  `outputs[0]` must never happen silently.** Both current backends do exactly
  that: the ORT `infer` returns `self.session.run(...)[0]` and the RKNN
  `infer` returns `result[0]`. That is correct for single-output
  classification and wrong for detection, segmentation and ASR. Until the
  backend interface returns all outputs, those workloads stay blocked, and
  `benchmark.py` must not be used as a YOLO correctness benchmark.
- **Timer boundaries are specified per stage.** Allocate/copy, inference-call
  wall time, decode, NMS and the task metric each get their own boundary.
  Reference validation never runs inside a measured region. Input acquisition
  is excluded for model-only experiments and included, explicitly, for
  end-to-end ones.
- **Generative models** report time to first token, tokens/s, maximum sequence
  length, KV-cache size and output quality as separate quantities.
- **Validation failures are stored as failures**, never dropped. This matches
  the verifier: `correct: false` rows are evidence.
- **Manifest.** Each run records: upstream commit; model and converted RKNN
  SHA256; dataset identity and hash; preprocessing and decoder code hashes;
  quantization dataset identity; tensor shapes, layout and types;
  runtime, toolkit and driver versions; board, OS and kernel; CPU governor and
  frequency; **requested** NPU core mask. These overlap #14's `run.json`
  design and should converge on one schema, not two.
- **Zero-copy** is recorded as observed, never inferred.

## Experiment matrix

For each workload that passes its phase gate, change **one** independent
variable at a time:

| Axis | Levels |
|---|---|
| Precision | fp16, int8 (only at matched accuracy) |
| Batch / input size | fixed per comparison |
| Core mask | requested value (see rules below) |
| Cold vs warm | first call after load vs steady state |
| Streams | 1 vs concurrent |
| Duration | standard run vs sustained 15 / 30 minutes |
| Boot | repeat on a different boot |

Capture p50, p95 and p99 and the full raw series. Repeated in-process samples
are not independent experimental units; the independent repeat invocation and
the different-boot repeat are. Existing issues cover parts of this matrix and
stay as they are: #19 (pipeline parallelism), #20 (STREAM co-run), #24 (bimodal
ResNet50 latency).

## Comparability rules not already in `CLAUDE.md`

The rules on timing semantics, host-vs-RK3576 inference, measurement defaults
and provenance are in [`CLAUDE.md`](../CLAUDE.md) and
[`methodology.md`](methodology.md). The additional rules:

- State input tensor dimensions, preprocessing (channel order, resize and
  interpolation, normalization, layout) and sample identities explicitly.
- Core masks are **requested, not proven accepted**. The runtime may
  substitute silently on RK3576, so a mask is reported as "requested".
- Multi-stream throughput and per-request latency need request IDs, queues and
  load-generator timing. Throughput is not latency.
- Power needs a separately calibrated physical meter; sysfs proxies are not
  power measurements (see KWS Stage 5, #33).
- Do not compare models that differ in task accuracy or input resolution as
  absolute architectural speedups.
- Do not normalize timings to TOPS without verified operation accounting and
  precision/sparsity semantics.
- A model name does not pin a model. Pin the upstream commit and the local
  SHA256 of every model and sample; a branch name such as `main` is not a pin.

## Verifier checks added with this roadmap

`scripts/recompute_summary.py` previously proved that a summary agrees with its
raw samples, not that the samples are sound: a duplicated iteration or a
negative duration that the summary faithfully reflects still passed. Per
`*_samples.jsonl` / `*_summary.json` pair it now also requires:

- every stage time numeric, finite and ≥ 0;
- each `(run, iteration)` unique, and each run's iterations exactly
  `0..iterations-1`;
- the runs in the samples, in `run_reports` and `0..repeats-1` to be one set;
- every `correct: true` row also `finite: true` and `shape_ok: true` (the rule
  `benchmark.evaluate()` applies);
- `repeats >= --min-repeats` (default 3), which makes G4's three runs
  machine-checked in `make verify` and `make evidence`. CI's smoke run uses
  `--repeats 1` and says so with `--min-repeats 1`.

Malformed rows are reported, not raised. A failed sample is **not** a verifier
failure: `benchmark.py` already exits non-zero on incorrect output (G3), and
the verifier's job is to confirm that summaries tell the truth about it.

## Mapping to issues

| Issue | Relationship |
|---|---|
| #3 | Audio track; YAMNet (P3) sits with it. KWS Stage 6 precedes MobileNetV2 |
| #14 | Backend lifecycle under the adapter contract; owns the all-outputs requirement and the shared manifest schema |
| #19, #20, #24 | Overlap the experiment matrix; unchanged |
| #37 | This roadmap (Phase 1); also tracks the later phases |
| #38 | Phase 2: MobileNetV2, after KWS Stage 6 |

## Not adopted, and why

| Proposed item | Why not |
|---|---|
| "Any incorrect sample → FAIL" in the audit | The verifier checks that summaries are truthful. Failed samples are recorded evidence, and `benchmark.py` already exits non-zero on them (G3). The proposal's own contract says failures are stored, not dropped |
| The `research_suite/` package and its `list` / `plan` commands | The catalog is the table above, and `plan` only printed JSON. A top-level package would also escape `make validate`, which syntax-checks only `scripts/` and `tests/` |
| `tests/test_suite.py` | Its cases are rebuilt in `tests/test_recompute.py` on real `benchmark.run_measurement` output |
| The hard-coded "≥ 3 runs" check | It became `--min-repeats`, so the one caller that legitimately differs (CI smoke) says so |
