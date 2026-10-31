# Pre-registration: MobileNetV2 fp16 vs int8 on ImageNetV2 (issue #38)

Committed and pushed **before any board run**. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed invocation is recorded as failed; the one registered re-run exception
is in "Re-run policy" below.

## Question and scope

MobileNetV2 is the third point on the classification size curve — tiny CNN →
MobileNetV2 (~0.3 GMACs) → ResNet50 (~4.1 GMACs). Two registered questions:

1. **Fidelity:** does the board's fp16 NPU execution reproduce the host fp32
   reference, per image and in aggregate top-1?
2. **Quantization cost:** how much top-1 accuracy does int8 cost against fp16
   on the same 1000 images, tested as a paired comparison?

- **Claims discipline:** all latency is **synchronous call wall time**, never
  NPU execution time, and is **never normalized to TOPS or any throughput
  rating**. Accuracy is top-1 on a fixed 1000-image subset with Wilson
  intervals; it is not an ImageNet-validation figure.
- **Not measured:** energy, power, thermal state, NPU execution time,
  device-side core behaviour.
- **ImageNetV2 reads lower than ImageNet validation by design.** The
  comparisons that count are **host vs board** and **fp16 vs int8**, both
  paired on the same images, not agreement with published ImageNet numbers.

## Device under test (fixed for all runs)

Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel `6.1.84-13-rk2410-nocsf`,
board copy `~/rk3576-harness` synced clean, one boot for all invocations.
Governors uncontrolled, as in #17/#24. librknnrt 2.3.2 at
`/usr/lib/librknnrt.so`, SHA256 `d31fc19c…738e8`, uniform across every
invocation. The board has no cv2 and no PIL, so every input is preprocessed on
the host and shipped as a tensor.

## Software and artifacts (fixed; SHA256 pinned)

Model source: rknn_model_zoo `examples/mobilenet` at commit
`837db8e992815ff8647eadb709f07067f4bc3a71` (its `download_model.sh` link for
the ONNX; `bell.jpg` from the same tree). Converted with rknn-toolkit2 **2.3.2**
— deliberately not 2.5.0, so the converter matches the board's runtime.

| Artifact | SHA256 |
|---|---|
| `mobilenetv2-12.onnx` | `10c7eccc10d48a50265ed7904e00673690d56d1653a8e1e90a4b2b69e5add47a` |
| `bell.jpg` (golden image) | `6153a0531ca7daf03edc3bfc0b771c2c5cb424ba6c537e9ff154534c7db0b8b8` |
| `mobilenetv2_input.npy` (golden input) | `a7b697c24a75115a79e14b281da7c4876d863f7fcd5afe94cd73440cd3d19efa` |
| `mobilenetv2_reference.npy` (golden fp32 reference) | `e4b8d66089c0e36526a5c8e449b41f5dc6d19110892d6e160da656313a23943b` |
| `mobilenetv2_tolerance_justification.json` | `1595154ce9f5da845eedc27cd5e183c6f1d6cdbdafab5dbe53e4b603d2f0d460` |
| **`mobilenetv2_rk3576.rknn` (fp16)** | `36af7838c6ded5764f126a6ae3c9a23bbc86bf1f04e457bee8cc4403ff5d72b2` |
| **`mobilenetv2_i8_rk3576.rknn` (int8)** | `a943fa371e2d79dd1a23d37d7599be40bf05ec24f7ab751174135cf2f41f71ac` |
| ImageNetV2 archive (matched-frequency) | `f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c` |
| `eval_inputs.npy` (1000 images) | `76d6de64198058d0ac897e4ec0efe4ea69dee11a848f5c1ea038fa574085dbaa` |
| `eval_images.csv` (labels) | `736f4fe37c0823463104bed2b25614b5316792663ea637c13814e9e566e23ee0` |
| `host_logits.npy` (per-image fp32 references) | `04103223948f1d3dbf3fa5b641055fbce516d22dfa0b0084b863afe19a3d3931` |
| `calibration_dataset.txt` (int8, 200 images) | `bc534d7312cd8927b88b002b8b66f6ebb1fa2921b21f828d7730bd2a0395f72b` |
| `mobilenetv2_contract.json` (per-image atol) | `ae58c142aa64b684a6204650c5777df5eb34491db088010d55babf263c38c4ae` |
| `imagenetv2_manifest.json` | `a998bfb88dbbcee03229578809af4945f20f8c283f5f7d6bf7eb2ed7502e891e` |

RKNN exports are **not byte-reproducible**, so the two `.rknn` SHA256s above
are the measured artifacts and are what the board must load; a rebuild is a
different artifact and would need a new registration.

### Preprocessing (fixed)

`scripts/prepare_mobilenetv2.preprocess`: direct resize to 224×224 with
`cv2.resize`'s INTER_LINEAR and no aspect-preserving crop (the zoo demo's
geometry), **BGR→RGB**, then the zoo's ImageNet mean/std applied **host-side**
rather than folded into the RKNN graph, giving contiguous float32 NCHW. The
colour order corrects the zoo demo, which feeds BGR while configuring RGB
statistics. Host-side normalization is what lets host and board consume
byte-identical tensors. The model output is **logits** — the graph ends in
`Gemm` and no softmax is applied anywhere.

### Corpus (fixed)

Hugging Face `vaishaal/ImageNetV2` (MIT, not gated), dataset revision
`d626240be2538720e83103a0e1178d24aca8b12c`, matched-frequency variant: exactly
10 images for each of 1000 classes, directory index = ImageNet-1k class index
= MobileNetV2 logit index. The committed selection rule, deterministic with no
RNG, is in `scripts/mobilenetv2_corpus.py`: within each class, members sorted
by filename; the **evaluation** subset takes rank 0 of every class (1000
images, one per class, class-balanced), and the **int8 calibration** subset
takes rank 1 of every class whose index is a multiple of 5 (200 images spread
over the label space). Different ranks make the two **disjoint by
construction**, and the builder asserts it.

## Protocol

- **Golden run:** `scripts/benchmark.py --backend rknn` on the stored
  `mobilenetv2_input.npy` against `mobilenetv2_reference.npy` with
  `--tolerance-basis mobilenetv2_tolerance_justification.json`, at the harness
  defaults (30 warm-up + 200 measured × 3 runs), one invocation plus an
  independent repeat, for **each** of fp16 and int8.
- **Corpus runs:** `scripts/mobilenetv2_eval.py --mode run --backend rknn`
  over `eval_inputs.npy`, one invocation plus a repeat, for each of fp16 and
  int8.
- **Vendor control:** the unmodified `rknn_benchmark` (as #18) on each `.rknn`,
  to separate Python call overhead from the runtime call. Descriptive; no
  prediction attaches to it.
- **Analysis:** `scripts/mobilenetv2_eval.py --mode analyze`, whose registered
  constants are in its header and are part of this registration. It decides
  P2–P5; P1 is decided by the golden runs' summaries.
- Board untouched between the start and the computed end of each detached run.

## Predictions

Drafted before any board run. P2–P5 are informed by the host and simulator
figures disclosed below; they are predictions of **board** behaviour, which no
run has produced.

- **P1, golden fidelity:** for both fp16 and int8, every one of the 600
  measured calls on the stored golden input is within **atol 0.1, rtol 0** of
  the stored fp32 reference (`all_correct` true), and top-1 is class **494**.
- **P2, fp16 matches the host per image:** board fp16 top-1 equals the host
  fp32 reference top-1 on **≥ 99.0%** of the 1000 images.
- **P3, fp16 accuracy tracks the host:** |board fp16 top-1 accuracy − **0.531**|
  **≤ 0.02**. The two are paired on identical inputs, so this is a fidelity
  check, not a sampling question.
- **P4, int8 costs accuracy, resolvably:** exact two-sided McNemar on the
  paired per-image correctness of fp16 vs int8 gives **p < 0.05** with int8 the
  worse arm.
- **P5, the per-image contract holds:** board fp16 output is within that
  image's registered atol (`mobilenetv2_contract.json`, min 0.08 / median 0.2 /
  max 0.9) on **≥ 99.0%** of images, counting an image as passing only if
  **every** call of it passes.
- **V, integrity:** every invocation records the pinned model/input/reference
  SHA256s, the registered protocol (30 / 200 / 3; atol 0.1 / rtol 0 on the
  golden path), `git_commit` with a clean tracked tree, one loaded runtime
  library equal to the pinned librknnrt SHA256, and one boot. The analyzer
  additionally refuses to run when the corpus inputs, labels, manifest or host
  references differ from the digests `mobilenetv2_contract.json` was registered
  against, so a regenerated corpus cannot silently reuse another corpus's
  per-image tolerances.

## Interpretation (fixed now)

- **#38's fidelity question is answered** when every invocation is valid and
  P1, P2, P3 and P5 each resolve.
- **`int8_quantifiable`** iff P4 resolves: the fp16→int8 top-1 cost is then
  reported as the paired difference with its exact McNemar p, and becomes the
  suite's int8 reference point for this size class.
- **A P4 FAIL with a large observed gap** would mean the test lacked power on
  1000 images, not that int8 is free; the gap would be reported with its
  interval and the residual filed.
- **A P2 or P5 FAIL with P1 PASS** would localize the problem to the corpus
  path (preprocessing, label mapping, or calibration) rather than the model, and
  is a finding, not a protocol error.
- **A P3 FAIL with P2 PASS** is arithmetically near-impossible and would
  indicate a label-mapping bug; it would be investigated before any accuracy
  claim is published.

## Re-run policy (registered now, before any run)

An invocation that fails **V** for an instrument or infrastructure reason
(board dropped off the network, runtime failed to load, truncated evidence)
may be re-run **once**, with the failed attempt disclosed in the results
document. An invocation may never be re-run because of the accuracy or latency
it measured. Any second failure ends the session; the residual is documented
and a follow-up filed.

## Disclosures: what was seen before this file

- **The host fp32 reference run.** Top-1 **531/1000 = 53.1%** on the
  evaluation subset, Wilson 95% [50.0%, 56.2%]. This is the figure P3 is
  written against. It also confirms the label mapping and preprocessing: a
  misaligned mapping would read ~0.1%, and ~53% is the expected ImageNetV2
  matched-frequency level for a model scoring ~72% on ImageNet validation.
- **The rk3576 simulator, over the same 1000 images** (not the board). Its
  fp16 top-1 agrees with the host fp32 reference on **997/1000** (99.7%,
  Wilson [99.1%, 99.9%]); its int8 top-1 agrees on **840/1000** (84.0%,
  Wilson [81.6%, 86.1%]). P2 and P4 are written against these: the simulator
  predicts the board, and whether the board follows it is what the run tests.
- **The golden contract from step 2a.** Simulator deviation 0.0226 against a
  reference peak of 17.47 gives atol 0.1 / rtol 0 (4.43× the deviation, 0.57%
  of peak); simulator and ORT agree on top-1 and all of top-5, at class 494
  ("chime, bell, gong").
- **No board run of this workload has happened.** No MobileNetV2 artifact has
  been executed on the board at all.
- A re-plan check against the issue's requirement: the zoo commit pinned here
  **is** the zoo's current HEAD, and rknn-toolkit2 2.5.0 exists but is
  deliberately not adopted, to keep the converter aligned with the board's
  librknnrt 2.3.2.

## Coverage — NOT measured

- **NPU execution time on the device: NOT measured.** All latency is
  synchronous call wall time, and is not normalized to TOPS or any rating.
- Energy, power and thermal state: **NOT measured** (boundary-3 energy for
  this workload is not in scope here).
- Device-side core execution and the accepted core mask (G0): **NOT measured**;
  masks are requested values.
- ImageNet validation accuracy: **NOT measured**; the corpus is ImageNetV2
  matched-frequency, which reads lower by design.
- Accuracy beyond top-1 on this 1000-image subset: not registered. No
  per-class recall or confusion matrix is claimed over 1000 classes from one
  image per class.
- int8 calibration sensitivity: **NOT characterized.** One calibration subset,
  chosen by the committed rule; the effect of a different subset or size is
  not measured.
- Preprocessing alternatives (aspect-preserving resize, the zoo demo's BGR
  feed, mean/std folded into the graph): not measured; one fixed preprocessing
  is registered.
