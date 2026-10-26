# ResNet50 through the 5-arm multicontext matrix — 2026-10-21 (issue #17)

Saturation test of the "model too small" hypothesis in
`docs/results-multicontext.md`: the tiny CNN (~1 ms, 70 KB) showed no
separate-cores advantage over the same-core control. **With ResNet50 (~27 ms
per call), separate cores (arm 3) outscale the same-core control (arm 5) in
all 6 repeats across two independent invocations; the per-repeat ranges do
not overlap.** That is host-visible evidence *consistent with* core-level
concurrency, the decisive outcome issue #17 names. It is not proof of
device-side parallelism (see Interpretation). All quantities are
host-observed.

## Workload and conversion provenance

- Source: airockchip/rknn_model_zoo `examples/resnet` @
  `837db8e992815ff8647eadb709f07067f4bc3a71`; ONNX fetched via the zoo's
  `download_model.sh` link (`make resnet50` pins both URLs).
  `resnet50-v2-7.onnx` 102,451,404 bytes, SHA256
  `868b9232278efd4da8f10b9a99070eeaa983cd32ffbb2883b111219114242bb1`
  (producer `rk`, opset 12, static batch 1). This file is **not**
  byte-identical to upstream onnx/models@8e893eb
  (`79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`,
  102,442,452 bytes). We used the zoo file because it
  is the copy pre-validated for rk3576.
- Image: zoo `dog_224x224.jpg`, SHA256
  `c350299c6283d5f62fecf1f845b6b3be9aafec8dff528ca09a129990f0a584b0`. Both hashes are
  enforced by `scripts/prepare_resnet50.py`.
- Toolkit: rknn-toolkit2 **2.3.2** (librknnc 2.3.2, e045de294f@2025-04-07)
  in `rkbase-convert:latest`; `scripts/convert_rknn.py` unchanged
  (`target_platform=rk3576`, `do_quantization=False`).
- Deviation from the zoo recipe: the zoo's `resnet.py` folds ImageNet
  mean/std into the RKNN config and defaults to i8 quantization. We
  normalize host-side into the stored input and do not quantize, so the
  RKNN model gets exactly the float NCHW tensor ONNX Runtime gets.
- Output `artifacts/resnet50_rk3576.rknn` 52,082,046 bytes, SHA256
  `0f754bf5fd0e6146c0a2c9a74e35dd5a9d2ec1d64cc23bc700ad90d51b6df120`
  (the measured artifact; `model_sha256` in both `run.json` files).
- Compiler behavior: 148 warnings, all `need parameter qtype, type is set
  to float16 by default` (fp16 lowering even unquantized). GlobalAveragePool
  and Gemm were both rewritten into Convs. Reported memory: 4312 KB internal,
  50,275.6 KB weights. Full logs are kept locally in
  `conversion_logs/{convert,prepare}_resnet50.log` (not committed).
- **The RKNN export is not byte-reproducible.** A rebuild from the same
  inputs (SHA256
  `5b9e6484c3b72b1a454ca8fc495d58031e191636b11e8b8141550783dbf1e4c8`) differs in 6,745 bytes across 16
  regions inside the first ~608 KB. The weight payload is identical. On the
  board, the rebuild produced the same max_abs_error and top-5 as the
  measured artifact. Input, reference, and justification regenerate
  byte-identically. The SHA256 of record is the measured artifact's.

## Correctness contract (replaces the NumPy oracle)

`reference_oracle.py`'s naive conv loops do not scale to ResNet50, so, as
issue #17 allows, the contract is defined differently:

| Element | Value |
|---|---|
| Stored input | zoo image, RGB, ImageNet mean/std, NCHW float32 (SHA256 `e912d821e6d8c0f11b968f91c443a28cd2164856aae7722551bba5a0f86a394c`) |
| Reference | ONNX Runtime 1.19.2 CPU, single-threaded, fp32 (SHA256 `d1ea19f0c757a0d8f275942775493e15e6816e4ce1fbd3457c00e8c9ab3c405e`; peak \|ref\| 13.913) |
| Tolerance scale | rknn-toolkit2 rk3576 simulator, same build config: max deviation **0.01291** |
| atol / rtol | **0.06** (4× scale rounded up to 1 sig. fig. = 4.65×; 0.43% of peak, limit 25%) / **0** |
| Semantic check | top-1 agreement (simulator and board probe): class 155 (Shih-Tzu); top-5 identical |
| Always enforced | finite outputs, matching element count (experiment's `evaluate`) |

The tolerance was fixed **before** any board call (`prepare_resnet50.py`,
unit-tested in `tests/test_resnet50_contract.py`). On the board, max_abs_error
was **0.020383** in every call: 5 probe calls (`scripts/probe_output.py`) and
all 8400 measured requests, bit-for-bit deterministic. That is 1.58× the
simulator scale, so the simulator is a scale and not a bound, as expected.
The tolerance still has 2.9× headroom. Nothing was widened. fp16 emulation in
NumPy, the approach `reference_oracle.py` uses for the small CNN, was not
attempted for ResNet50.

## Setup

- Board: ROCK 4D (RK3576, 2 NPU cores), loaded `/usr/lib/librknnrt.so` 2.3.2
  (SHA256 `d31fc19c…c738e8`, recorded in run.json), driver 0.9.8,
  rknn-toolkit-lite2 2.3.2, Python 3.11.2, kernel 6.1.84-13-rk2410-nocsf.
- `scripts/multicontext_experiment.py` **unchanged**, defaults: 30 warm-up +
  200 requests per context per arm execution, 3 randomized repeats. No
  request reduction was needed: arm executions took 5.0–8.4 s.
  Invocation 1 used seed 20261020 and invocation 2 (independent repeat, new
  process) seed 20261021. 4200 requests per invocation, zero failures.
- The runtime warns on every call that it converts the NCHW input to NHWC
  host-side. That work is inside the timed call, as it was for the small CNN.
- During invocation 2 only, a 1 Hz sysfs sampler logged NPU/DDR devfreq and
  NPU temperature (a side channel, not synchronized to requests).

## Results (median throughput across repeats; p50 pooled per arm)

| Arm | Config | Inv. 1 rps | Inv. 1 per-repeat | Inv. 2 rps | Inv. 2 per-repeat | p50 (ms) inv1 / inv2 | Host overlap |
|---|---|---|---|---|---|---|---|
| 1 | 1 ctx @ core 0 | 36.95 | 34.02–37.24 | 29.83 | 29.69–37.29 | 26.7 / 33.4 | — |
| 2 | 1 ctx @ core 1 | 37.07 | 29.86–37.11 | 30.63 | 29.74–37.34 | 26.7 / 33.5 | — |
| 3 | 2 ctx @ cores 0+1 | **55.10** | **54.97–63.67** | **55.05** | **54.51–63.02** | 36.2 / 33.4 | 0.998 (one 0.82) |
| 4 | 1 ctx @ mask 0_1 | 38.81 | 33.38–39.62 | 34.60 | 32.75–35.59 | 24.9 / 30.1 | — |
| 5 | 2 ctx @ core 0 (control) | 47.65 | 47.50–48.25 | 48.35 | 47.95–48.73 | 40.9 / 40.8 | 0.996–0.997 |

Fairness was 1.00 in every two-context execution.

**The finding (arm 3 vs arm 5, absolute throughput):** median 1.16× (inv. 1)
and 1.14× (inv. 2). The slowest arm-3 repeat (54.51 rps) is still 1.12× the
fastest arm-5 repeat (48.73 rps).

Ratios to arm 1, as computed by the script: separate cores 1.49× / 1.85×,
same-core control 1.29× / 1.62×, dual mask 1.05× / 1.16×, core 1 vs core 0
1.00× / 1.03×. They differ between invocations because arm 1 itself is
bimodal (below), so **these ratios are not the finding**.

## Interpretation (hedged, per handoff discipline)

1. **Arm 3 clearly outscales the same-core control**, which the tiny CNN did
   not. Arm 5 is flat at ~48 rps in all 6 repeats, whatever the host state;
   it behaves like a ceiling for two contexts requesting one core. Arm 3
   exceeds that ceiling every time. This is consistent with requests on the
   second requested core making progress concurrently with core 0. It is not
   proof:
   only requested masks are known (the runtime substitutes silently, G0), no
   device timestamps exist, and an extra per-context cost specific to
   sharing one core would produce the same host-side signature.
2. **Scaling is far from 2×.** Arm 3 reaches ~55 rps against ~74 rps for two
   independent fast-state single contexts. Per-request latency rises from
   26.4 ms to 30.7 ms in the fast state and from 33.5 ms to 36.2 ms in the slow
   state. Some shared resource limits the pair. Candidates we cannot tell
   apart from the host: DDR bandwidth (~50 MB of fp16 weights read per
   inference, ≈2.8 GB/s at 55 rps from weights alone), partial
   runtime/driver serialization, the per-call host-side NCHW→NHWC re-layout,
   and the GIL. **Follow-up (#18):** with one process per context, separate
   cores reach ~68 rps (Python processes) and ~78 rps (vendor C binary,
   `rknn_run` only), so the shared interpreter was the main limit here; see
   `docs/results-process-parallelism.md`. **Qualified by #25:** pinned to the
   A72 cluster, thread mode reaches ~65–66 rps here. For ResNet50, most of
   this gap was placement (#24), not the interpreter; see that document's
   2026-10-26 section.
3. **Two-context pipelining also helps on one core.** Arm 5's ~20.8 ms
   between completions is shorter than one context's ~26.8 ms call, so at
   least ~6 ms per call is work that overlaps with another context's device
   execution. Single-call wall time is not device time.
4. **Host-state bimodality.** Single-context p50 sits at either ~26.5 ms
   (~37 rps) or ~33.5 ms (~30 rps), and arm 3 moves with it (55 vs 63 rps).
   Arm 5 never moves. In invocation 2, every measured window sampled NPU at
   950 MHz and DDR at 2736 MHz, so sampled NPU/DDR DVFS does not explain it
   (at 1 Hz resolution). Because only the device-bound arm 5 is
   insensitive, the varying component looks host-side. That fits CPU
   frequency or big.LITTLE placement of the calling thread (RK3576 has 4×A72
   and 4×A53), but **neither was measured**. One arm-3 execution (inv. 2,
   repeat 2) had its two contexts in different modes (p50 29.3 vs 36.1 ms,
   overlap 0.82), which fits per-thread placement.
5. **Cores are symmetric** (arm 2 ≈ arm 1). **Dual mask 0_1** is
   indistinguishable from a single core: per-repeat ranges overlap. It is
   also clearly below two separate contexts.
6. The tiny-CNN null result still stands for that model. Together with this
   result, the "model too small" hypothesis is **supported, not
   established**: with ~1 ms calls, separate cores did not beat the control;
   with ~27 ms calls, they do.

## NOT measured

Device-side core execution or timestamps; the accepted core mask (not
exposed, G0); GIL hold/release; CPU frequency and thread-to-core placement
(no affinity was set); NPU/DDR frequency during invocation 1 (invocation 2
only, 1 Hz, not request-synchronized); memory bandwidth; power; thermal state
beyond the 1 Hz NPU temperature samples (52.7–66.5 °C); quantized (i8)
ResNet50; batch > 1; inputs other than the one stored image.

## Provenance

Both `run.json` files record `git_commit` 2164a6b with `git_dirty=true`. The
board copy is not a git checkout of this branch: its HEAD is stale, and files
are synced by copy. Before running, `benchmark.py` and
`multicontext_experiment.py` on the board were checked byte-identical (MD5)
to `origin/main` 5f6a9d7. `scripts/probe_output.py` was copied only for the
probes and then removed. run.json also carries the loaded librknnrt path and
SHA256, model/input/reference hashes, arm order per repeat, seed,
resolved packages, load averages, and the coverage map. Raw evidence stays
local and uncommitted: `results_multicontext_resnet50{,_repeat,_probe}/`,
run logs, and `results_multicontext_resnet50_repeat_dvfs.log`. Re-running
`--reanalyze` on both result directories reproduced each `analysis.json`
byte-identically. The workload is reproducible with `make resnet50`; the
RKNN hash differs on each rebuild (see above).
