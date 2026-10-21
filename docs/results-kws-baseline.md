# MLPerf Tiny KWS (DS-CNN) baseline — 2026-10-21 (issue #3, Stage 0)

First vertical slice of the wake-word direction (see
`docs/design-wake-word-slice.md`). The MLPerf Tiny keyword-spotting reference
model ran as a deterministic, non-streaming workload on the ROCK 4D NPU
through the unchanged `scripts/benchmark.py`. Results:

- **Timing:** 1200 board samples over two independent invocations, all
  recomputed independently. Inference-call run medians were
  1304.5–1357.5 µs.
- **Correctness: FAILED on the board.** Every board sample has
  max_abs_error 4.368e-4 against the pre-registered atol of 3e-4. The
  error is deterministic and its cause is identified: the NPU's fp16 softmax
  output floors tiny probabilities at the fp16 minimum normal (2⁻¹⁴) and
  places the peak one fp16 step below 1.0.
- **Top-1:** the board matched the reference ("on") in all 1200 samples and
  all 5 probe calls.
- **No tolerance was widened.** The contract fix is Stage 1 of the roadmap
  (`docs/results-kws-stage1.md`). Stage 1's softmax-stripped model passed a
  logits-level contract fixed before its board run. Its board logits also
  confirm that this failure is in the fp16 softmax output, not upstream of
  it.

All timing quantities are host-observed synchronous call wall times.

## Workload provenance

- Source: mlcommons/tiny **v1.1** (`360bf095d4620057cbda8c73a507b2a61341c669`),
  fp32 SavedModel `kws_ref_model/` plus the int8 `kws_ref_model.tflite`
  (used only for the input's quantization parameters). Exact files, sizes,
  and SHA256 are listed in the design doc and enforced by
  `scripts/prepare_kws.py`. `make kws` fetches and builds everything.
- Upstream's `kws_ref_model_float32.tflite` is **not fp32**: its conv
  weights are int8 (dynamic-range quantization). It was rejected after
  ORT and TFLite disagreed by 1.26e-5 (design doc).
- Export: TensorFlow 2.15.1, tf2onnx 1.16.1 (`rkbase-kws`, image
  `sha256:febc2ed0…44e1`), opset 13, static batch 1, NCHW input,
  generated names renumbered by `canonical_names()`. Output
  `kws_ref_model.onnx` 98,307 B, SHA256
  `561e89829bfa8fdcb8533014f9025011a3629588763fc82e34dc75d608bda9d9`.
  BatchNorm is folded. Ops: Conv×9, Relu×9, Reshape×2, AveragePool, Gemm,
  Softmax. Two full rebuilds reproduced the ONNX, input, TensorFlow output,
  reference, and justification byte-identically.
- tf2onnx's raw output is **not** byte-reproducible. Its generated-name
  counter (`const_fold_opt__66` vs `__68`) changed from run to run even with
  `PYTHONHASHSEED` fixed: three variants were seen across eleven exports, with
  identical values and topology. `canonical_names()` renumbers those names
  in graph order and sorts the initializers, and all variants map to the
  same bytes (unit-tested).
- Stored input: `g_kws_inputs[0]` from the reference submission, dequantized
  with scale 0.5847029 and zero point 83, NCHW `(1, 1, 49, 10)`, SHA256
  `230504823f6732620d78112465f11e8e238717700876c005a3e40742a90e7d17`.
  Upstream does not document the source clip or its label.
- Conversion: rknn-toolkit2 **2.3.2** (librknnc 2.3.2, e045de294f@2025-04-07)
  in `rkbase-convert` (`sha256:d57d19fe…e7ad`), `scripts/convert_rknn.py`
  unchanged (`target_platform=rk3576`, `do_quantization=False`).
  - 12 `qtype ... set to float16 by default` warnings: fp16 lowering even
    unquantized, including the output operator.
  - AveragePool and Gemm were rewritten into Convs, and Softmax became an
    `exSoftmax13` op.
  - The compiler planned every compute op (14) on the NPU; only the
    input/output operators are on the CPU. That is a compile-time plan, not
    an observation of execution.
  - Reported memory: 89 KB weights, 33.6 KB internal.
- **Measured artifact:** `kws_rk3576.rknn` 254,896 B, SHA256
  `b6dd92fba7ee3d2158596708dafb5a085e831a1a2e2df31d80c9e259521a92c3`
  (the `model_sha256` in both board summaries). A rebuild from the
  identical canonical ONNX gave `d89772f1…c84e`, which differs from the
  measured file in 7,409 bytes at the same size. As
  documented for ResNet50, the RKNN export is not byte-reproducible. Whether
  the weight payload is identical was **not** checked for this model.
- Full logs stay local and uncommitted:
  `conversion_logs/{prepare_kws_export,prepare_kws_reference,convert_kws}.log`.

## Correctness contract (fixed before any board call)

| Element | Value |
|---|---|
| Reference | ONNX Runtime 1.19.2 CPU, single-threaded, fp32. SHA256 `3cdef9e7ba31085e0e082201abe6cb908df3e03b8a1fe77bde55aa0959993084`; peak \|ref\| 0.9999485 (class 5, "on") |
| Conversion fidelity | ORT vs TensorFlow SavedModel: max deviation **1.5e-10**, top-5 identical (limit atol = rtol = 1e-5) |
| Tolerance scale | rk3576 simulator, same build config: max deviation **5.15e-5**. It equals 1 − peak, consistent with the simulator rounding the peak to 1.0. Its top-1 matched. |
| atol / rtol | **3e-4** (4× scale rounded up = 5.8×; 0.03% of peak, limit 25%) / **0** |
| Justification | `artifacts/kws_tolerance_justification.json`, SHA256 `8be3b9c312341798f7eeedc2c162ea375773d5e98ac67007ab30d6f6e57abf9f`, embedded in every summary via `--tolerance-basis` |

atol = 3e-4 was fixed before the first board call. Canonicalizing the ONNX
later changed only the justification's embedded `onnx_sha256`. The
simulator deviation, atol, and rtol regenerated unchanged, and the recorded
runs embed the regenerated file.

### Board outcome: contract violated, deterministically

The untimed probe (`scripts/probe_output.py`, 5 calls) failed **before** any
timed run. The timed runs were then recorded against the unchanged
tolerance. Every call returned the same vector, read back with an untimed
diagnostic call on the recorded artifact; the superseded artifact returned
the identical vector:

| Class | Reference (ORT fp32) | Board (RKNN fp16 output) |
|---|---|---|
| on (peak) | 0.9999485 | **0.99951171875** = 1 − 2⁻¹¹, the next fp16 value below 1.0 |
| off | 3.95e-5 | **6.103515625e-5** = 2⁻¹⁴ |
| unknown | 1.14e-5 | 2⁻¹⁴ |
| other 9 classes | 3e-12 … 2.5e-7 | 2⁻¹⁴ each |

- max_abs_error **4.3678e-4** in all 1200 timed samples and all 5 probe
  calls. That is 1.46× the atol and 8.5× the simulator scale. All outputs
  were finite, element counts matched, and the output shape/dtype was
  `[1, 12]` float32 (after the runtime's conversion).
- 2⁻¹⁴ is the smallest **normal** fp16 number. The NPU's softmax floors
  every probability at it, which is not flush-to-zero, and the outputs sum
  to 1.00018. Because all eleven non-peak classes tie, the board's ranking
  below top-1 carries no information: top-5 overlap with the reference is
  2/5 (ties resolve to the lowest index).
- The simulator reproduced neither effect. Its max deviation (5.15e-5)
  equals 1 − peak. Flooring "down" (2.4e-7) at 2⁻¹⁴ would alone have
  produced 6.08e-5, so the simulator did not floor. The simulator is a scale, not a bound,
  and here the board left the scale.
- Interpretation (hedged): the board's error is a property of how the fp16
  softmax output is represented, not evidence of a wrong computation
  upstream of softmax. The top-1 class is preserved. Pre-softmax values
  were **not** observed, so that last point is inferred, not measured.
- Consequence: an absolute tolerance on saturated softmax probabilities is
  the wrong contract for an fp16-output NPU. Stage 1 of the roadmap replaces
  it with a logits-level contract and/or an fp16 floor derived analytically,
  fixed before its own board run. Raising atol to fit this observation
  would be post-hoc and is not done.

## Setup

- Board: ROCK 4D (RK3576), loaded `/usr/lib/librknnrt.so` 2.3.2 (SHA256
  `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`,
  recorded as `runtime_library`), driver 0.9.8, rknn-toolkit-lite2 2.3.2,
  Python 3.11.2, kernel 6.1.84-13-rk2410-nocsf.
- The board was exclusive: no other benchmark/experiment process, and load
  average 0.02/0.02/0.00 at both snapshots.
- `benchmark.py` defaults: 30 warm-up + 200 measured iterations × 3 runs
  per invocation, plus one independent repeat invocation in a new process,
  run back to back. Requested core mask 0; the accepted mask is not
  observable (G0).
- Both invocations ran detached via `nohup`. They exit with `FAIL: 600/600
  samples failed validation` *after* writing samples and summaries; that is
  the designed behavior for a correctness failure.

## Results (board, per run; µs)

| Invocation | Run | inference median | inference p95 | inference max | total median | preprocess median | postprocess median |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 1320.9 | 1481.8 | 1747.4 | 1389.0 | 31.6 | 39.0 |
| 1 | 1 | 1357.5 | 1499.9 | 1911.5 | 1422.8 | 25.1 | 39.9 |
| 1 | 2 | 1321.0 | 1503.1 | 1870.3 | 1387.3 | 31.0 | 39.5 |
| 2 (repeat) | 0 | 1320.3 | 1419.4 | 1844.3 | 1388.9 | 28.9 | 40.1 |
| 2 (repeat) | 1 | 1313.0 | 1450.4 | 1733.6 | 1383.9 | 29.9 | 40.3 |
| 2 (repeat) | 2 | 1304.5 | 1469.2 | 9536.1 | 1372.8 | 28.6 | 39.9 |

Run-median range: 36.6 µs within invocation 1 and 15.8 µs within invocation 2.
The six medians span 1304.5–1357.5 µs. Invocation 2, run 2 contains one
9.5 ms outlier, which leaves its median and p95 essentially unaffected; its
cause was not observed. `scripts/recompute_summary.py` reproduced every
statistic of both summaries from the raw JSONL (PASS).

**Superseded pair (same day, not the record):**
- An earlier pair of invocations measured an RKNN built from a
  pre-canonicalization ONNX export (`5c89edaa…25d6`). That export had the
  same values and topology as the canonical one; only its generated names
  differed.
- The measured artifact was `abf3bb92…7ca9`. It gave the identical
  deterministic max_abs_error (4.3678e-4) and top-1.
- Its run medians were 1270.0–1280.7 µs (invocation 1) and 1142.4–1157.8 µs
  (invocation 2).
- It is kept only as evidence of invocation-to-invocation variation: across
  the four invocations, run medians span 1142–1358 µs. Its raw evidence is
  archived locally.

Host gate (`make kws-host`, ORT CPU in `rkbase` on Docker Desktop's x86-64
VM, one invocation): 600/600 samples matched the reference exactly
(max_abs_error 0.0, atol = rtol = 1e-5); inference-call medians 87.0–87.1 µs;
recompute PASS. **This characterizes the host VM. It says nothing about
RK3576 latency.**

## Claims (hedged)

1. On this board, one synchronous `RKNNLite.inference` call on the DS-CNN
   takes ~1.30–1.36 ms of wall time (run medians of the recorded pair).
   This is **call wall time**, including Python binding, the runtime's
   NCHW→NHWC input re-layout (warned on every call), and driver overhead.
   It is **not** NPU execution time, which was not observed.
2. Variation between invocations is larger than variation within one.
   The recorded pair is consistent (1304.5–1357.5 µs). The superseded pair
   sat at two distinct levels (~1275 and ~1150 µs) with non-overlapping
   ranges. This resembles the host-state bimodality seen for ResNet50
   (`docs/results-multicontext-resnet50.md`). CPU frequency and thread
   placement were not measured, so the cause is not established.
3. These medians are of the same order as the 70 KB small CNN's
   (1125–1160 µs, `docs/results-board-baseline.md`). That is consistent
   with per-call overhead dominating at this model size. It is not a
   measurement of device-side cost.
4. The pre-registered numeric correctness contract **failed** on the board.
   Top-1 agreement held in 100% of calls. No accuracy claim is made: there
   is one input, with an unknown ground-truth label.

## NOT measured

- **Energy at every boundary:** inference energy, subsystem energy, and
  whole-device energy (issue #3's three boundaries). No proxy or estimate is
  given.
- NPU execution time or device-side timestamps; the accepted core mask.
- Pre-softmax (logit) values on the board. Stage 1 later measured them with
  a softmax-stripped model.
- CPU frequency, thread placement, memory bandwidth, memory footprint at run
  time (only the compiler-reported sizes above), and thermal state.
- Detection accuracy, missed detections, false activations; any audio
  acquisition, feature extraction, or streaming stage; inputs other than
  the one stored sample.
- Quantized (i8) RKNN; batch > 1; a host repeat invocation (the host run is
  a gate, not a baseline).
- Whether the RKNN rebuilds share an identical weight payload.

## Provenance

- Both board summaries record `git_commit` 7892488 with `git_dirty=true`.
  The board copy is not a checkout of this branch: files are synced by
  copy, and its HEAD is stale.
- Before running, the board's `scripts/benchmark.py` was replaced with this
  branch's version (MD5 `cb38f5c200134c754cf8049217c16ed8`, which adds
  `--tolerance-basis`). `probe_output.py` matched `origin/main`
  (MD5 `68f3f547…6480`).
- Summaries also carry the loaded librknnrt path and SHA256,
  model/input/reference hashes, resolved packages, load averages, the
  embedded tolerance justification, and the coverage map.
- The host summary's `git_commit` is null: the container cannot resolve a
  worktree's `.git` file.
- Raw evidence stays local and uncommitted:
  `results_board_kws{,_repeat}/`, `results_kws_host/`,
  `results_board_kws{,_repeat}_run.log`, `results_board_kws_probe.json`, and
  the superseded pair under `results_board_kws_superseded/`.
