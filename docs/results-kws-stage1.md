# MLPerf Tiny KWS — Stage 1: an fp16-fit correctness contract (issue #3)

Stage 0 (`docs/results-kws-baseline.md`) ended with a pre-registered
correctness contract that **failed** deterministically on the board:
max_abs_error 4.368e-4 against atol 3e-4. The cause was the NPU's fp16 softmax
output, not a wrong computation. Small probabilities were floored at the fp16
minimum normal (2⁻¹⁴), and the peak landed one fp16 step below 1.0. Top-1 held
in every call. That tolerance stays failed and is not widened.

Stage 1 replaces the contract. This document is committed in two steps:

1. **Pre-registration** (this section through "Board protocol"): both
   contracts, their derivations, the exact artifacts, and the decision rules.
   It was committed and pushed **before** any Stage 1 board call.
2. **Board outcome** (appended afterwards). If a contract fails, that is a
   finding to report. It is not a reason to tune the contract.

**Result (2026-10-21):** pre-registration commit `f07323d`, pushed before the
board run.
- **Contract L PASSED.** All 1200 timed samples over two invocations, plus
  5 untimed probe calls, came in at a deterministic max_abs_error of
  **1.087e-2** against atol 0.05. Top-1 is "on", and top-5 matches the
  reference exactly.
- **Contract P holds** on a fresh probe of the Stage 0 artifact. This is a
  retrodiction, as stated before the run. Its first independent test, on
  the Stage 2 corpus, **failed** (349/1000 clips). The 2⁻¹⁴ floor described
  below holds only for saturated outputs (`docs/results-kws-stage2.md`).
- **fp16 output stage documented:** the 2⁻¹⁴ floor applies to every class
  below the minimum normal, including four that fp16 subnormals could
  represent. The peak sits one step below its round-to-nearest value of 1.0.
  Both hold whether the comparison uses the fp32 reference or the board's
  own logits.
- **Timing:** the stripped model's calls were faster than the same-session
  Stage 0 control by **150–187 µs**. Run medians were 1110–1130 µs vs
  1280–1298 µs, with the pre-registered all-below rule met. This is
  host-observed synchronous call wall time.

## Pre-registration

### Contract L (decisive): logits level, softmax removed from the model

| Element | Value |
|---|---|
| Model | The Stage 0 canonical ONNX (`561e8982…a9d9`) with its trailing `Softmax` removed by `prepare_kws.strip_softmax()`. That function accepts only a single Softmax over the last axis that produces the sole graph output; nothing else changes. The output is the Gemm logits, renamed `logits`. `kws_ref_model_logits.onnx` is 98,119 B, SHA256 `f54e2f32e6bf603857cd38f8547d3a4a7aeb84132b91cf4267762d22780be1de` |
| Reference | ORT 1.19.2 CPU fp32, single-threaded, on the stored Stage 0 input (`23050482…7d17`). `kws_reference_logits.npy`, SHA256 `23035b88dfb67cd588b899f8274e852efe10e86db6bc17bebf0b3196cf27ebcc`. Logits range from −15.245 ("silence") to +11.264 ("on", top-1); the runner-up is "off" at +1.126 |
| Strip fidelity | float64 host softmax of the reference logits vs the Stage 0 probability reference: max deviation **2.1e-8** (limit atol = rtol = 1e-5), top-5 identical. The strip removed exactly the softmax |
| Tolerance scale | max(rk3576 simulator deviation, fp16 output rounding floor). Simulator, same build config as `convert_rknn.py`: **1.087e-2** (on "silence"). fp16 rounding floor: half an fp16 ULP at the largest \|logit\|, 2⁻⁷/2 = **3.9e-3**. The output tensor is fp16 (`OutputOperator FLOAT16`), so no board output can be held tighter than this. The simulator dominates |
| atol / rtol | **0.05** (4× scale rounded up to one significant figure = 4.6×; 0.33% of peak \|logit\|, limit 25%) / **0** |
| Discrimination | All 12 reference logits exceed atol in magnitude (smallest: "unknown", −0.114). Under Stage 0's probability atol (3e-4), only 1 of 12 reference values (the peak) exceeded the tolerance |
| Semantic check | top-1 must match the reference ("on"). The top-1 margin is 10.14, which is 203× atol |
| Always enforced | finite outputs, matching element count |
| Justification | `artifacts/kws_logits_tolerance_justification.json`, SHA256 `928aa1abd95f53d8946aab7acdc76695b96d3a1b671aac1fe10251f9a7e0d0df`. It embeds the reference and simulator logits plus the Stage 0 justification's SHA256, and is embedded in every summary via `--tolerance-basis` |

The simulator's logits are all fp16-representable. Their per-class deviations
range from 1.1e-3 to 1.09e-2, which is 0.1–1.4 fp16 ULPs at their magnitudes.
As in Stage 0, the simulator is a **scale, not a bound**. "down" (−3.997) and
"up" (−3.952) are 0.045 apart, which is less than 2 × atol. Their order may
swap inside the contract, so the ranking below top-2 is reported, not
enforced.

Host gate (`make kws-logits-host`, `rkbase` `sha256:ecd5df33…4a00`): 600/600
samples match the reference logits exactly; recompute PASS.

**Softmax evaluated host-side.** If every logit is within δ of the reference,
every softmax probability satisfies |p′ − p| ≤ p·(e^{2δ} − 1), because
p′ᵢ/pᵢ = e^{Δzᵢ}/Σⱼ pⱼe^{Δzⱼ} ∈ [e^{−2δ}, e^{2δ}]
(`fp16_output_stage.softmax_relative_bound`, unit-tested for tightness). At
δ = atol = 0.05, contract L therefore implies that a float64 host softmax of
the board logits reproduces **every** reference probability within **10.5%
relative**, including the 3e-12 ones. This follows from L, so it is reported,
not counted as a separate gate. For scale, the simulator's logits give 1.7%.

### Contract P (fp16 output model): probability level, original model

This is the "analytically derived fp16 floor". It covers the unmodified
softmax model as converted, whose output stage is fp16. Each output element
may differ from the fp32 reference probability p by at most

  bound(p) = max(2⁻¹⁴, ulp₁₆(p))

- **Below the minimum normal:** a softmax that does not emit fp16 subnormals
  may floor the value to 2⁻¹⁴ or flush it to 0. Either way the error is
  < 2⁻¹⁴.
- **At or above the minimum normal:** one ULP, not half an ULP, so the bound
  also covers an implementation that does not round to nearest. Examples are
  an approximate reciprocal of the exponential sum, or rounding down.
- top-1 must match, outputs must be finite, and the element count must match.

**Caveat, stated before the run:** contract P was formulated **after**
Stage 0's board output on this same input had been seen, and that output
satisfies it. Its max error/bound is 0.9999999: every floored class sits just
inside 2⁻¹⁴ by construction, and the peak is at 0.89 of one ULP. On this
input P is therefore a **retrodiction**, a consistency check of the fp16
explanation, not independent evidence. It becomes an independent test only on
inputs whose board output has not been seen (the Stage 2 corpus). The
decisive Stage 1 test is contract L.

### fp16 reference values for the output stage

| Quantity | Value |
|---|---|
| Minimum normal | 2⁻¹⁴ = 6.1035e-5 |
| Minimum subnormal | 2⁻²⁴ = 5.96e-8 |
| Largest value below 1.0 | 1 − 2⁻¹¹ = 0.99951171875 (step below 1.0: 4.88e-4) |
| Step above 1.0 | 2⁻¹⁰ = 9.77e-4 |
| ULP at the logit magnitudes | 2⁻⁷ = 7.8e-3 on [8, 16); 2⁻⁸ on [4, 8); 2⁻¹⁰ on [1, 2); 2⁻¹⁴ near 0.11 |

From the Stage 0 vector, `describe_fp16_softmax()` documents the following:
- All 11 non-peak reference probabilities are below 2⁻¹⁴, and all 11 were
  output as exactly 2⁻¹⁴.
- Four of them ("down", "up", "off", "unknown") are ≥ 2⁻²⁴, so fp16
  subnormals could have represented them. The output stage still floored
  them.
- The peak's round-to-nearest fp16 value is 1.0. The board returned one step
  below it, and the output sums to 1.00018.

### Decision rules (fixed now)

1. **Contract L passes** only if every timed sample (2 invocations ×
   3 runs × 200) and every untimed probe call is within atol = 0.05 /
   rtol = 0, finite, element-count-correct, and top-1 = "on".
   `scripts/recompute_summary.py` must PASS on both result directories. Any
   failure is reported with analysis, and Stage 1 stops there.
2. **Contract P** is evaluated on 5 untimed probe calls of the **Stage 0
   measured artifact** (`b6dd92fb…92c3`, still on the board). It is reported
   with the retrodiction caveat above.
3. **fp16 output-stage behavior** is documented from the board's own logits.
   `describe_fp16_softmax(board softmax output, float64 softmax(board
   logits))` shows how the NPU's softmax represents the probabilities implied
   by the NPU's own logits. This removes the fp32-vs-fp16 upstream difference
   from the comparison.
4. **Timing attribution.** Across Stage 0's four invocations, run medians
   spanned 1142–1358 µs, and variation between invocations exceeded
   variation within one.
   - A same-session control invocation of the Stage 0 artifact runs between
     the two stripped-model invocations (order A–B–A).
   - The stripped model is called faster only if **all six** of its run
     medians lie below **all three** of the control's.
   - Even then, the difference is host-observed synchronous call wall time.
     It is consistent with the cost of the removed softmax/output operator,
     not a measurement of it.

### Measured artifacts (pre-registered)

| Artifact | SHA256 |
|---|---|
| `kws_logits_rk3576.rknn` (206,321 B; the file that will be measured) | `d8f1bd2ea97822fd1d607ccbaef220150bc826a740fbc4ca3111189a2b3f2249` |
| `kws_ref_model_logits.onnx` | `f54e2f32e6bf603857cd38f8547d3a4a7aeb84132b91cf4267762d22780be1de` |
| `kws_reference_logits.npy` | `23035b88dfb67cd588b899f8274e852efe10e86db6bc17bebf0b3196cf27ebcc` |
| `kws_logits_tolerance_justification.json` | `928aa1abd95f53d8946aab7acdc76695b96d3a1b671aac1fe10251f9a7e0d0df` |
| `kws_input.npy` (unchanged from Stage 0) | `230504823f6732620d78112465f11e8e238717700876c005a3e40742a90e7d17` |
| Stage 0 control / contract P: `kws_rk3576.rknn` | `b6dd92fba7ee3d2158596708dafb5a085e831a1a2e2df31d80c9e259521a92c3` |
| Stage 0 reference `kws_reference.npy` | `3cdef9e7ba31085e0e082201abe6cb908df3e03b8a1fe77bde55aa0959993084` |

Conversion: rknn-toolkit2 2.3.2 in `rkbase-convert` (`sha256:d57d19fe…e7ad`),
`convert_rknn.py` unchanged.
- **fp16 lowering:** 4 `qtype ... set to float16 by default` warnings,
  against 12 for the Stage 0 model.
- **Op plan:** 13 compute ops, all planned on the NPU. The pooling and Gemm
  are rewritten into Convs as before, and the `exSoftmax13` op is gone. Only
  the input and output operators (both FLOAT16) are on the CPU. This is the
  compiler's plan, not an observation of execution.
- **Reported memory:** 87 KB weights, 33.6 KB internal, against 89 KB /
  33.6 KB for Stage 0.
- **Reproducibility:** three builds from the byte-identical ONNX gave three
  different RKNN files (`b1107ee5…`, `d8ebefc9…`, `d8f1bd2e…`). The RKNN
  export is not byte-reproducible (as in Stage 0). The third build is the
  pre-registered artifact.
- **What does reproduce:** the stripped ONNX, the reference logits, and the
  justification regenerate byte-identically. Regenerating Stage 0's
  justification with this branch's code also reproduces `8be3b9c3…bf9f`.

### Board protocol

The board is exclusive (`pgrep -f benchmark` empty) and runs librknnrt 2.3.2
from `/usr/lib`. The board copy's `scripts/probe_output.py` is replaced with
this branch's version (adds `--record-outputs`); `benchmark.py` is already
identical (MD5 `cb38f5c2…6ed8`).

```
probe_output.py --model artifacts/kws_logits_rk3576.rknn --reference artifacts/kws_reference_logits.npy \
    --input artifacts/kws_input.npy --atol 0.05 --rtol 0 --record-outputs --out results_board_kws_logits_probe.json
benchmark.py --backend rknn --model artifacts/kws_logits_rk3576.rknn --input artifacts/kws_input.npy \
    --reference artifacts/kws_reference_logits.npy --atol 0.05 --rtol 0 \
    --tolerance-basis artifacts/kws_logits_tolerance_justification.json --out results_board_kws_logits
benchmark.py --backend rknn --model artifacts/kws_rk3576.rknn --input artifacts/kws_input.npy \
    --reference artifacts/kws_reference.npy --atol 3e-4 --rtol 0 \
    --tolerance-basis artifacts/kws_tolerance_justification.json --out results_board_kws_control   # expected FAIL (Stage 0 contract)
benchmark.py ... (as the first) --out results_board_kws_logits_repeat
probe_output.py --model artifacts/kws_rk3576.rknn --reference artifacts/kws_reference.npy \
    --input artifacts/kws_input.npy --atol 3e-4 --rtol 0 --record-outputs --out results_board_kws_softmax_probe.json
```

Host side: `recompute_summary.py` on all three result directories. Then
`fp16_output_stage.py --logits-probe … --softmax-probe … --out
results_kws_stage1_analysis.json` (in `rkbase`) evaluates contracts L and P
and the fp16 description.

## Board outcome

Run 2026-10-21 04:49:32–04:49:42 UTC on the exclusive board (`pgrep` empty,
load average 0.00 at start). The sequence was probe → logits → control →
logits repeat → softmax probe, detached via `nohup`. Every summary and probe
records:
- `runtime_library` `/usr/lib/librknnrt.so`, SHA256
  `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`
  (2.3.2);
- the pre-registered model, input, and reference SHA256s;
- for the logits runs, the embedded justification `928aa1ab…e0df`.

`scripts/recompute_summary.py` reproduced every statistic of all three result
directories from the raw JSONL (PASS).

### Contract L: passed

| Class | Reference (ORT fp32) | Simulator | Board | Board − reference |
|---|---|---|---|---|
| down | −3.99716 | −3.99219 | −3.99219 | +0.00497 |
| go | −8.20419 | −8.20312 | −8.20312 | +0.00107 |
| left | −11.57974 | −11.57031 | −11.57031 | +0.00942 |
| no | −12.96913 | −12.96094 | −12.96094 | +0.00820 |
| off | 1.12562 | 1.12402 | **1.12500** | −0.00062 |
| **on** (top-1) | 11.26372 | 11.25781 | 11.25781 | −0.00591 |
| right | −8.70967 | −8.70312 | −8.70312 | +0.00654 |
| stop | −10.54471 | −10.53906 | −10.53906 | +0.00565 |
| up | −3.95239 | −3.95117 | **−3.94922** | +0.00318 |
| yes | −11.40661 | −11.39844 | −11.39844 | +0.00817 |
| silence | −15.24524 | −15.23438 | −15.23438 | **+0.01087** |
| unknown | −0.11397 | −0.11273 | **−0.11194** | +0.00203 |

- **Agreement:** max_abs_error was 1.0869e-2 in every one of the 1200 timed
  samples and 5 probe calls. That is 0.22× atol. All outputs were finite,
  and the shape/dtype was `[1, 12]` float32 after the runtime's conversion.
  Every call returned the same vector, and every value is fp16-representable.
  Top-5 is `[on, off, unknown, up, down]`, identical to the reference.
- **Board vs simulator:** the board matched the simulator bit for bit on
  9 of 12 logits. It differs on "off" (+1 fp16 ULP), "up" (+1 ULP), and
  "unknown" (+7.9e-4, or 13 ULPs at that small magnitude). The worst-case
  element is "silence" in both, so here the board's max deviation equals the
  simulator's.
  - Unlike Stage 0, the board stayed within the simulator's scale.
  - It is still one input. It does not show that the simulator bounds the
    board.
- **Host-side softmax** (float64) of the board logits reproduces every
  reference probability within **1.69% relative**, against the analytic
  10.5% implied by contract L. That includes the 3.1e-12 "silence" class,
  which the fp16 softmax output reports as 6.1e-5, 2×10⁷ times too large.
  Absolute error is 2.8e-7.

### Contract P (retrodiction): holds

The fresh 5-call probe of the Stage 0 artifact (`b6dd92fb…92c3`) returned
the Stage 0 vector exactly in every call: peak 1 − 2⁻¹¹, all others 2⁻¹⁴.
- max_abs_error is 4.368e-4.
- Max error/bound is 0.9999999, from the floored classes, which sit just
  under 2⁻¹⁴ by construction. The peak's ratio is 0.89.
- The same output across two board sessions is consistent with a
  deterministic output stage.
- As pre-registered, this pass is not independent evidence: the vector had
  been seen before P was written.

### fp16 behavior of the output stage (documented)

`describe_fp16_softmax()` was evaluated against the fp32 reference **and**
against float64 softmax of the board's own logits. Both comparisons give
identical counts:

| Property | Observation |
|---|---|
| Classes whose probability is below the fp16 minimum normal (2⁻¹⁴) | 11 of 12 |
| ...output as exactly 2⁻¹⁴ | **11 of 11**. Not flushed to zero, no subnormal outputs |
| ...that fp16 subnormals could have represented (≥ 2⁻²⁴) | 4 ("down", "up", "off", "unknown"). The output stage floored them anyway |
| Peak probability (board logits → float64 softmax) | 0.9999482. Round-to-nearest fp16 gives 1.0 |
| Peak output | 0.99951171875 = 1 − 2⁻¹¹: **one fp16 step below** the round-to-nearest value (the step below 1.0 is 2⁻¹¹, the step above is 2⁻¹⁰) |
| Output sum | 1.00018 = 1 − 2⁻¹¹ + 11·2⁻¹⁴ |

- The softmax input (the board's logits) is accurate to 1.1e-2, and its
  host softmax is accurate to 1.7% relative. The fp16 softmax output loses
  this in two ways:
  - **min-normal floor:** every probability under 6.1e-5 is reported as
    6.1e-5;
  - **near-1.0 resolution:** the peak is quantized to a 4.9e-4 grid and
    lands one step low.
- This supports Stage 0's hedged interpretation, now with the pre-softmax
  values observed: the error is in how the fp16 softmax represents its
  output, not upstream of it.
- *How* the op produces the peak (an approximate reciprocal, rounding toward
  zero, or the floored terms inflating the normalizer) is **not**
  identified. The output-only observation cannot separate these
  explanations.

### Timing (board, per run; µs)

| Invocation | Model | Run | inference median | inference p95 | inference max | total median | preprocess median | postprocess median |
|---|---|---|---|---|---|---|---|---|
| A | stripped (logits) | 0 | 1129.8 | 1224.2 | 1599.9 | 1201.2 | 29.5 | 39.7 |
| A | stripped (logits) | 1 | 1123.9 | 1233.5 | 1585.2 | 1191.4 | 28.4 | 39.7 |
| A | stripped (logits) | 2 | 1114.2 | 1230.7 | 1644.3 | 1179.8 | 27.6 | 39.6 |
| B | Stage 0 control (softmax) | 0 | 1279.8 | 1407.3 | 3804.0 | 1343.7 | 26.9 | 39.3 |
| B | Stage 0 control (softmax) | 1 | 1297.6 | 1435.6 | 4099.0 | 1367.3 | 29.2 | 39.5 |
| B | Stage 0 control (softmax) | 2 | 1289.5 | 1459.7 | 1881.7 | 1354.9 | 27.1 | 39.1 |
| A (repeat) | stripped (logits) | 0 | 1110.2 | 1191.3 | 1554.2 | 1177.2 | 29.4 | 39.0 |
| A (repeat) | stripped (logits) | 1 | 1111.6 | 1217.8 | 1636.2 | 1180.2 | 29.7 | 38.9 |
| A (repeat) | stripped (logits) | 2 | 1115.4 | 1244.0 | 1717.8 | 1185.2 | 29.7 | 39.2 |

- **Spread within each model:** the stripped model's run medians span
  1110.2–1129.8 µs (19.6 µs, across both invocations). The control's span
  1279.8–1297.6 µs (17.8 µs).
- **Attribution rule met:** all six stripped run medians lie below all three
  control medians. The gap between run medians is 150.0–187.4 µs, about 13%
  of the control's call time.
- **Control vs Stage 0:** the control re-measured the identical Stage 0
  artifact and failed its Stage 0 contract again, as expected: 600/600
  samples at 4.368e-4. Its medians sit 7–78 µs below Stage 0's recorded
  pair (1304.5–1357.5 µs) but inside the four-invocation envelope
  (1142–1358 µs). This is invocation-level variation again.
- **Interpretation (hedged):**
  - The A–B–A order brackets the control with the stripped model, so a
    drift during the session is unlikely to explain a gap that appears
    in both directions.
  - The ~170 µs is consistent with the cost of the removed `exSoftmax13`
    operator: its NPU dispatch and the fp16 output handling around it.
  - It is a difference in **synchronous call wall time**, not a measurement
    of NPU softmax execution time, which was not observed.
  - The two RKNN files also come from different builds, so a build-level
    difference is not excluded.
- **Outliers:** the control's runs 0–1 contain 3.8 ms and 4.1 ms maxima,
  whose cause was not observed.
- **Comparison with the small CNN:** the stripped DS-CNN's medians now sit
  at the level of the 70 KB small CNN (1125–1160 µs,
  `docs/results-board-baseline.md`). This is consistent with per-call
  overhead dominating. It is not a device-side comparison.

### Claims (hedged)

1. With the softmax evaluated host-side, the rk3576 NPU's fp16 execution of
   the MLPerf Tiny DS-CNN meets a contract fixed before the run:
   - logits within 0.05 absolute of the fp32 reference (observed 1.09e-2,
     deterministic);
   - every probability within 1.7% relative after a float64 host softmax.

   This is one input with an unknown ground-truth label, and no accuracy
   claim follows.
2. Stage 0's failure is localized to the fp16 softmax output representation:
   a min-normal floor plus near-1.0 quantization one step low. It is not
   upstream computation. This is now observed, not inferred.
3. On this board and day, removing the softmax op shortened the synchronous
   call by ~150–190 µs. This is host-observed wall time, not NPU time.

### NOT measured

- **Energy at every boundary** (inference, subsystem, whole device). No proxy
  or estimate is given.
- NPU execution time, device-side timestamps, the accepted core mask, and
  per-op device timing (including the softmax op's own cost).
- CPU frequency, thread placement, memory bandwidth, run-time memory
  footprint, and thermal state.
- Inputs other than the stored sample. Contract P has no independent test
  yet (that needs Stage 2's corpus). Detection accuracy, and every audio,
  feature, or streaming stage, are also not measured.
- Whether the three stripped RKNN builds share an identical weight payload.

### Provenance

- **Board summaries** record `git_commit` 7892488 with `git_dirty=true`,
  because the board copy is synced by file copy, not checked out. Only
  `scripts/probe_output.py` was replaced (MD5 `3fa60de1…948b`, this
  branch). `benchmark.py` (`cb38f5c2…6ed8`) and `recompute_summary.py`
  (`838c8a8f…7d1d`) were unchanged.
- **Analysis:** `scripts/fp16_output_stage.py` ran in `rkbase` and
  re-evaluated contract L from the recorded logits against the justified
  atol/rtol. It did not trust the probe's own flag.
- **Raw evidence stays local and uncommitted:**
  - `results_board_kws_logits{,_repeat}/` and `results_board_kws_control/`;
  - `results_board_kws_{logits,softmax}_probe.json` and
    `results_board_kws_stage1_run.log`;
  - the run script, kept as `results_board_kws_logits/stage1_board.sh`;
  - `results_kws_stage1_analysis.json`, `results_kws_logits_host/`, and
    `conversion_logs/{prepare_kws_logits,convert_kws_logits}.log`.
