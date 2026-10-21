# MLPerf Tiny KWS — Stage 3: on-board feature extraction as a timed stage (issue #3)

Stages 0–2 fed the DS-CNN precomputed MFCC features. Stage 2's features came
from upstream's TensorFlow pipeline, run once on the host. Stage 3 moves
feature extraction onto the board: pinned WAV clips go through WAV decode,
MFCC extraction, the NPU inference call, and argmax in one process, and every
boundary is timed. The decisive measurements are:

- the **per-stage latency split**: feature extraction against the inference
  call;
- **feature equivalence**: the board-extracted features must match the
  TensorFlow pipeline within a tolerance justified and fixed beforehand
  (contract F).

Correctness downstream of the features uses Stage 2's contract L, unchanged.

This document is committed in two steps, as in Stages 1–2:

1. **Pre-registration** (this section through "Board protocol"): the
   extractor, the subset, both contracts, the decision rules, and every pinned
   artifact. It was committed and pushed **before** the host-side equivalence
   check on the subset and before any Stage 3 board call.
2. **Outcome** (appended afterwards). A failing contract is reported as a
   finding. Tolerances are not adjusted after data has been seen.

**Result (2026-10-21):** pre-registration commit `7d73fa3`, pushed before
the host-side subset check and the board run.

| Decisive quantity | Outcome |
|---|---|
| Contract F (features vs TF float32, atol 0.002) | **PASSED: 100 / 100 clips** (Wilson 95% [96.3%, 100%]) on all 18 board extractions and all 6 host extractions; worst clip 0.070 atol, median 0.005 |
| Contract L (board logits on board-extracted features) | **PASSED: 100 / 100 clips** on all 18 calls; worst clip 0.45 atol_i, median 0.22 |
| Per-stage split, A72 (pass medians, µs) | decode 121–143, preprocess 273–315, **MFCC 1373–1531**, **inference call 1140–1299**, postprocess 34–41, total 2919–3324 |
| Per-stage split, A53 (pass medians, µs) | decode 226–232, preprocess 432–440, **MFCC 2488–2550**, **inference call 2103–2199**, postprocess 70–71, total 5359–5464 |

- **Feature extraction costs more than the inference call** at both
  placements.
  - MFCC alone is 45–47% of a clip's wall time, and the inference call 39–40%.
  - With decode and preprocess added, the CPU front end takes 1.8–2.0 ms of
    3.3 ms on A72.
- **Placement:** every stage is slower on the A53 cluster, by 1.4–1.8×
  (MFCC and the inference call both ~1.65×). All of A53's pass-median ranges
  are disjoint from A72's (decision rule 4). Unpinned runs
  are **not distinguished from A72** in any stage.
- **Determinism:** NumPy extraction was bit-identical across passes and
  invocations within each placement. A53 and A72 extractions differ in 81 of
  49,000 elements, all of magnitude below 1.3e-14. The logits were
  bit-identical across all 18 calls of every clip.

## Pre-registration

### Feature extractor: `scripts/mfcc.py`, NumPy only

The board venv holds numpy 1.26.4 and rknn-toolkit-lite2 2.3.2, and nothing
else is needed. `mfcc.py` implements upstream `get_dataset.py`'s MFCC branch
(`is_training=False`) as Stage 2 ran it in TensorFlow (`kws_corpus.mfcc_fn`),
op for op:

| TensorFlow op (Stage 2) | `mfcc.py` |
|---|---|
| `tf.cast(int16)`, `x / reduce_max(x)` (max, not max \|x\|), zero-pad to 16000 | `waveform()`; raises on an empty, over-long, or non-positive-peak clip |
| fixed 2-sample pad-and-slice | omitted: it is an identity on a one-second signal |
| `tf.signal.stft(480, 320, fft_length=None)` with the periodic `hann_window` | `sliding_window_view(...)[::320]`, `hann_window()`, `np.fft.rfft(n=512)` |
| `tf.abs` | `np.abs` |
| `linear_to_mel_weight_matrix(40, 257, 16000, 20, 4000)` | `mel_weight_matrix()`, the same formula (mel = 1127·ln(1 + f/700), DC row zeroed) |
| `tensordot`, `log(mel + 1e-6)` | `@`, `np.log` |
| `mfccs_from_log_mel_spectrograms(...)[..., :10]` | `dct_matrix()`: unnormalized DCT-II times 1/√(2·40), first 10 columns |

- **Arithmetic:** float64 throughout. numpy 1.26's FFT computes in float64
  whatever the input. The features are cast to the model's float32 input at
  the end. TensorFlow ran the same ops in float32, so bit equality is
  neither expected nor claimed.
- **Constants:** the window, mel matrix, and DCT matrix are built once, before
  the timed loop (`MfccFrontEnd.__init__`).
- **Why no pip package:** none is needed. librosa and python_speech_features
  default to other conventions (Slaney mel weights, orthonormal DCT, centered
  frames). Matching TF with them would mean configuring each convention and
  validating them anyway, and the board venv would gain scipy and its native
  dependencies. Pure NumPy reproduces the TF ops directly.
- **Single source:** `kws_corpus.py` now imports the MFCC parameters and
  `decode_wav` from `mfcc.py`. Its TF graph gained a dtype parameter, and
  float32 stays the default. Stage 3's tolerance step re-ran that float32 graph
  on all 1000 clips and reproduced Stage 2's `test_features.npy` byte for byte.
- **Development** used only clips outside the subset below. On 60 of them,
  NumPy agreed with TF float64 to 3.7e-6 (float32 output rounding) and with
  TF float32 to 7.4e-5.
- Pinned: `mfcc.py` SHA256
  `2c046c54b9b764c3d8c693d75b6c65c349810867e72c92ecfbea73e08933b889`, embedded
  in the contract. Analysis refuses a run whose extractor hash differs.

### Clips: a seeded subset of kws01

`kws_corpus.py --stage clips` (rkbase, no TensorFlow) fetched only the test
archive. It rebuilt the kws01 list and WAVs, and they reproduced Stage 2's
clip-list SHA256 `59f99a03…d889` and WAV-list SHA256 `56447c94…1f74`.
`pipeline_eval.py --mode tolerance` drew the subset:
`RandomState(3).choice(1000, 100, replace=False)`, sorted.

| Item | Pin |
|---|---|
| `artifacts/kws_stage3/subset.csv` (subset index, corpus index, clip id, label, samples, WAV SHA256) | `d29b7bac9e573724989b2bd31377cd261fc7299363b01fc1d9c84db4aa56da46` |
| The 100 WAVs: SHA256 of their per-file SHA256 list | `846425d0e373e42e91fb7df59bebd72a90ee74a683eeca46c767d1006490f160` |

- **Class counts:** go 12, unknown 12, silence 11, no 9, on 9, up 9, yes 8,
  down 7, right 7, stop 7, left 5, off 4.
- **Clip length:** all 100 clips are the full 16000 samples, so no subset clip
  exercises the zero-padding branch.
- **Host fp32 on the subset:** Stage 2's ORT references classify 91 of the 100
  correctly. This is context only; Stage 2 is the accuracy measurement.
- **Board copy:** the WAVs are copied to the board, and `--mode run` checks
  every WAV's SHA256 against `subset.csv` before the first call. WAVs are
  never committed.

### Contract F: feature equivalence (new)

**Rule.** Every element of every extracted feature tensor must lie within
**atol_F = 0.002** (rtol 0) of Stage 2's TF float32 feature for that clip
(`test_features.npy`, `b64e5a59…204b`). The tensor must also be finite and
have 490 elements.

**Derivation** (`--mode tolerance`, rkbase-kws). The scale is TensorFlow's
own float32 arithmetic error: the same TF graph is run in float32 and in
float64, and the scale is max |tf32 − tf64|.
- It is derived on the **900 kws01 clips not in the subset**. The subset is
  held out of the derivation.
  - Scale: **3.30e-4**, at corpus clip 151, frame 33, coefficient 9 (value
    −2.01).
  - Per-clip worst deviation over those 900 clips: median 8.7e-6, p95 4.9e-5.
- atol_F = 4 × scale rounded up to one significant figure, the margin used by
  every tolerance in this repository (`simulator_tolerance.choose_atol`).
  That gives 1.3e-3, rounded up to **0.002**.
- **Why this scale:** an implementation that computes the same math exactly
  differs from TF float32 by TF's own float32 error, at most 1× the scale. A
  float32 implementation adds its own error of similar size, so it stays
  within about 2× by the triangle inequality. The 4× margin covers either.
- **Model relevance:** 0.002 is **0.34%** of the int8 feature step (0.5847).
  That step is the resolution of upstream's published int8 kws01 features,
  which Stage 2 matched within 1 LSB. The derivation refuses any atol above
  10% of that step.
- **Discrimination:** plausible implementation errors, checked on the 900
  derivation clips:

| Wrong front end | Clips where it changes the features | Rejected by F | Median worst error / atol |
|---|---|---|---|
| Symmetric Hann window (`np.hanning`) instead of TF's periodic one | 900 | **900** | 27 |
| 480-point FFT, no zero-padding to 512 | 900 | **900** | 383 |
| Normalized by max \|x\| instead of upstream's max x | 448 | **431** | 780 |

The 17 max-|x| clips that pass have a negative extreme only slightly larger
than the positive one, so the gain change stays below atol.

- **Prediction (TF only; registered, not a gate):** on the 100 held-out
  clips, TF float32 vs float64 deviates by at most **1.40e-4** (0.07 atol_F).
  NumPy computes the float64 math, so contract F is predicted to pass with a
  wide margin.
- `artifacts/kws_stage3/feature_tolerance.json`, SHA256
  `b846aee7b2a0555c8e089e33768ae81d12690ab7c96021463c9c242595600e6e`. Two
  derivations gave byte-identical files.

### Contract L on the board-extracted features (Stage 2, unchanged)

- **Rule:** each board call on board-extracted features must be finite, have
  12 elements, stay within **atol_i** of the clip's reference logits (rtol 0),
  and match the reference top-1.
- **Reference:** Stage 2's ORT fp32 logits, computed on the TF features. L
  therefore tests the whole on-board path (NumPy features → NPU) against the
  TF-feature fp32 reference.
- **Per-clip atol_i:** recomputed with Stage 2's derivation
  (`corpus_eval.clip_tolerance`) from a fresh rk3576 simulator pass over all
  1000 TF-feature clips.
  - The simulator's fp16 logits reproduced Stage 2's recorded abbreviation
    `16b42224…9f80`. Only the abbreviation had been committed, so the full
    SHA256 is now recorded:
    `16b42224b54258ae00d1d22fdc35e9fd18b9d42c5ea42163a3e3803e98f79f80`.
  - The host references reproduced `785da7a6…8b8d`.
  - The regenerated logits ONNX reproduced `f54e2f32…e1de`.
- **atol_i on the subset:** 0.02 (1 clip), 0.03 (15), 0.04 (41), 0.05 (27),
  0.06 (8), 0.07 (6), 0.08 (2). The simulator sets the scale on 97 clips; the
  fp16 output floor sets it on 3.
- **Near tie:** subset index 6 (corpus 61, `right_6e916de8_nohash_1.wav`).
  Its reference top-1 margin, 0.047, is within 2·atol_i. It is one of Stage
  2's five near-tie clips.
- `artifacts/kws_stage3_contract.json` holds every per-clip atol_i and
  reference logit, contract F, and all pins. SHA256
  `e4940b9cc512e50a9f94ad5bd5d300f41c5569001b002edc4b60c570ae907f28`. Two
  derivations gave byte-identical files.

### The timed pipeline (`pipeline_eval.py --mode run`)

Per clip, with `time.perf_counter_ns` boundaries (`timed_pipeline`):

| Stage | Boundary |
|---|---|
| `decode_us` | WAV bytes, already in memory → int16 samples (`wave` parse, format check) |
| `preprocess_us` | int16 → float64 one-second waveform, x / max(x), zero-pad |
| `mfcc_us` | framing, window, 512-point rFFT, magnitude, mel, log, DCT → contiguous float32 NCHW (1, 1, 49, 10) |
| `inference_us` | `RKNNLite.inference` on those features: **synchronous call wall time, not NPU time** |
| `postprocess_us` | float32 flatten + argmax |
| `total_us` | t0 → t5 |

- **Not timed:**
  - WAV file reads: every WAV is read and SHA256-checked once, before the
    loop.
  - Construction of the extractor constants.
  - Correctness checks, which run host-side from the raw rows.
- **Raw evidence per invocation:** `pipeline_rows.jsonl` (per call: stage
  times, top-1, all 12 logits) and `features.npy` (every extracted tensor,
  [passes, clips, 1, 49, 10]), both hashed in `pipeline_run.json`. No
  statistic is computed on the board.
- **Model:** the fp16 logits RKNN measured in Stages 1–2, `d8f1bd2e…2249`.
- **Placement** (#24: CPU placement is an uncontrolled latency factor on this
  board). Each invocation runs under a CPU affinity set at exec with
  `taskset`, which needs no root:
  - `a72`: cpus 4–7, the Cortex-A72 cluster per `lscpu`;
  - `a53`: cpus 0–3, the Cortex-A53 cluster;
  - `unpinned`: cpus 0–7.
  - The process verifies its `Cpus_allowed_list` against the request before
    any call (`--expect-cpus`).
  - The front end is single-threaded (`OPENBLAS_NUM_THREADS=1`,
    `OMP_NUM_THREADS=1`). The RKNN runtime's own threads inherit the
    affinity.
  - The cpufreq governor (`ondemand`) and each policy's current frequency are
    recorded before and after each invocation. They are not controlled.
- **Protocol:** 3 placements × (invocation + independent repeat), each 3
  passes over the 100 clips. Each pass starts with 30 discarded full-pipeline
  warm-up calls on subset clip 0. That gives 18 extractions and 18 inference
  calls per clip.

### Decision rules (fixed now)

1. **Identity.** `--mode analyze` accepts a board run only if all of these
   hold:
   - its model SHA256 is `d8f1bd2e…2249`;
   - its subset SHA256 is `d29b7bac…da46`;
   - its extractor SHA256 is the pinned `mfcc.py`.

   Every WAV is SHA256-checked on the board before the first call, and the
   process's allowed CPUs must equal the requested placement.
2. **Contract F** holds on the subset only if **all 100 clips** pass on every
   extraction: 18 on the board, and 6 host-side (`make kws-stage3-host`: 2
   invocations × 3 passes, ORT). Otherwise the pass rate (Wilson), the failing
   clip ids, and the worst error/atol are reported. The tolerance is not
   revised.
3. **Contract L** holds only if all 100 clips pass on all 18 board calls.
   Failures are reported as in Stage 2.
4. **Latency split (decisive).** For each placement and pass, the median and
   p95 of every stage are reported, plus the median per-clip share of
   `total_us` spent in `mfcc_us` and in `inference_us`.
   - A difference between two placements is claimed for a stage only if
     their pass medians (6 each) form **disjoint ranges**. Otherwise the
     placements are reported as not distinguished.
   - All times are host-observed wall time. `inference_us` is synchronous
     call wall time.
5. **Descriptive only:**
   - whether extraction is deterministic across all 18 calls;
   - board vs host extraction bit-identity (the same NumPy code on aarch64
     and x86-64);
   - distance to TF float64;
   - board logits vs Stage 2's board logits for the same clips on TF
     features;
   - top-1 accuracy k/100. This is not an accuracy measurement; Stage 2 is.

### Board protocol

The board is exclusive (`pgrep -f benchmark` / `pgrep -f eval` empty) and
runs librknnrt 2.3.2 from `/usr/lib`.
- The board copy's git tree is not modified. This branch's `mfcc.py`,
  `pipeline_eval.py`, and `prepare_kws.py` go in the gitignored
  `results_board_kws_stage3_code/`. Its tracked `benchmark.py` (`386017fa…`)
  and `probe_output.py` (`e2e22c6f…`) are identical to this branch's.
- `subset.csv` and the 100 WAVs are copied to `artifacts/kws_stage3/`.
- `scripts/kws_stage3_board.sh` runs detached under `nohup`. Order: a72, a53,
  unpinned, then the three repeats.

Host side: the result directories are pulled, then `make kws-stage3-analyze`
(in `rkbase`) computes every statistic from the raw rows.

### Host provenance

- `rkbase` `sha256:ecd5df33…4a00`: clips, host runs, analysis.
- `rkbase-kws` `sha256:febc2ed0…44e1`: TF float32/float64 features, contract
  F derivation.
- `rkbase-convert` `sha256:d57d19fe…e7ad`: simulator, contract L atol_i.
- The same images as Stage 2.

## Outcome

Run 2026-10-21 19:48:17–19:48:37 UTC on the exclusive board (`pgrep` empty,
load average 0.00 at start) as one detached script. The board copy of
`scripts/kws_stage3_board.sh` has SHA256 `771c7d3c…1de6`.
- **Every invocation recorded:**
  - `runtime_library` `/usr/lib/librknnrt.so`, SHA256 `d31fc19c…38e8`
    (2.3.2, the same as Stage 2);
  - model `d8f1bd2e…2249`, subset `d29b7bac…da46`, and extractor `mfcc.py`
    `2c046c54…b889`, all re-checked by `analyze`;
  - `Cpus_allowed_list` equal to the requested placement;
  - `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`.
- **Code on the board:** `pipeline_eval.py` `b04e7913…`, which is commit
  `48365ee`. That commit changed only an analysis-side descriptive metric
  after the pre-registration commit; it did not touch the run path or either
  contract.
- **cpufreq:** both policies used the `ondemand` governor. They read 2016
  (A53) and 2208 (A72) MHz before every invocation. After the A53-pinned
  invocations the idle A72 policy read 408 MHz. These are snapshots, not a
  trace.
- **Host check:** `make kws-stage3-host` ran in `rkbase`
  (`sha256:ecd5df33…4a00`) at the pre-registration commit, before the board
  run. The worktree's `.git` is not visible inside the container, so
  `git_commit` is null there.
- **Analysis:** `make kws-stage3-analyze` produced
  `results_kws_stage3_analysis.json` (SHA256 `f19d55f0…`).

### Contract F: passed

- **Host (ORT run, x86-64, NumPy 1.26.4):** 100 / 100 clips on 6 extractions.
  - Worst element 1.39e-4 = **0.070 atol_F**. That is the registered
    prediction: TF float32 vs float64 on the subset is 1.40e-4.
  - Distance to TF float64: at most 3.7e-6. 48,019 of 49,000 elements are
    exactly TF float64 rounded to float32.
  - ORT logits on the NumPy features stay within 3.4e-5 of the TF-feature
    reference, with top-1 identical on every clip.
- **Board (aarch64, NumPy 1.26.4):** 100 / 100 clips on all 18 extractions,
  with the same worst-element ratio, 0.070. Per-clip worst error / atol:
  median 0.005, p95 0.029.
- **Board vs host extraction:** 48,782 of 49,000 elements are bit-identical.
  The rest differ by at most 6.6e-15, in coefficients whose true value is
  about 0 (≲ 1e-14 in magnitude). The same holds between A53 and A72 on the
  board (81 elements, ≤ 3.8e-15).
  - The A72-pinned and unpinned extractions are bit-identical to each other.
  - **Hypothesis, not tested:** OpenBLAS picks its matrix-multiply kernel by
    the core type it starts on, so the summation order in the mel and DCT
    products follows placement. Either way, the differences are 11 orders of
    magnitude below atol_F.

### Contract L on board-extracted features: passed

- All 1800 calls (100 clips × 3 placements × 2 invocations × 3 passes) were
  finite and had 12 elements. Each was within its clip's Stage 2 atol_i, with
  the reference top-1.
  - Worst error/atol_i per clip: median 0.22, p95 0.36, max 0.45. Stage 2,
    on TF features over all 1000 clips, gave median 0.22 and max 0.57.
  - The near-tie clip (subset 6, corpus 61) did not swap.
- **Logits:** bit-identical across all 18 calls of every clip, at every
  placement. The sub-1e-14 feature differences between placements do not
  survive the NPU's fp16 input.
- **vs Stage 2's board logits on the TF features** (same RKNN, same clips;
  descriptive):
  - 976 of 1200 logits are bit-identical, and so are all 12 logits of 25
    clips.
  - The largest difference is 0.0156, two fp16 steps at |logit| ∈ [8, 16).
  - The NumPy-vs-TF feature differences (≤ 1.4e-4) are enough to move some
    fp16 roundings. They stay far inside contract L.
- **Accuracy (descriptive):** 91 / 100 [83.8%, 95.2%], with top-1 identical
  to host fp32 on all 100 clips. Stage 2 is the accuracy measurement.

### Per-stage latency split (decisive)

Per pass, median / p95 in µs. Host-observed wall time throughout.
`inference_us` is synchronous call wall time, not NPU time.

| Placement | Inv. | Pass | decode | preprocess | **MFCC** | **inference call** | postprocess | total | MFCC share | call share |
|---|---|---|---|---|---|---|---|---|---|---|
| a72 | 1 | 0 | 141.8 / 164.7 | 311.4 / 343.1 | 1511.7 / 1574.8 | 1296.9 / 1384.9 | 39.1 / 41.3 | 3296.9 / 3413.5 | 0.455 | 0.393 |
| a72 | 1 | 1 | 143.3 / 168.5 | 310.1 / 337.4 | 1483.1 / 1543.7 | 1297.1 / 1408.9 | 39.3 / 41.8 | 3284.3 / 3394.0 | 0.453 | 0.397 |
| a72 | 1 | 2 | 120.9 / 176.1 | 272.6 / 368.5 | 1373.5 / 1655.1 | 1140.2 / 1514.0 | 34.4 / 46.7 | 2919.0 / 3792.0 | 0.463 | 0.388 |
| a72 | repeat | 0 | 141.4 / 171.5 | 311.6 / 333.9 | 1530.8 / 1593.2 | 1296.0 / 1399.6 | 40.9 / 43.8 | 3324.4 / 3443.1 | 0.461 | 0.390 |
| a72 | repeat | 1 | 142.4 / 153.0 | 315.3 / 349.8 | 1507.4 / 1578.8 | 1294.0 / 1374.2 | 40.7 / 42.9 | 3313.4 / 3418.1 | 0.455 | 0.393 |
| a72 | repeat | 2 | 142.8 / 169.4 | 311.3 / 332.7 | 1509.6 / 1570.6 | 1298.6 / 1416.4 | 40.8 / 43.8 | 3316.1 / 3481.7 | 0.455 | 0.393 |
| a53 | 1 | 0 | 229.1 / 270.3 | 438.0 / 490.1 | 2519.2 / 2643.3 | 2122.6 / 2261.5 | 70.6 / 73.5 | 5385.5 / 5603.9 | 0.469 | 0.393 |
| a53 | 1 | 1 | 230.1 / 284.6 | 440.3 / 496.3 | 2513.1 / 2593.8 | 2103.3 / 2252.9 | 70.5 / 75.4 | 5359.2 / 5534.0 | 0.469 | 0.391 |
| a53 | 1 | 2 | 232.3 / 278.6 | 433.2 / 526.9 | 2506.9 / 2617.8 | 2198.8 / 2375.5 | 70.2 / 75.2 | 5463.5 / 5640.1 | 0.462 | 0.402 |
| a53 | repeat | 0 | 225.9 / 277.4 | 434.1 / 486.8 | 2502.5 / 2614.9 | 2119.4 / 2288.9 | 70.8 / 74.6 | 5360.4 / 5597.1 | 0.466 | 0.395 |
| a53 | repeat | 1 | 226.0 / 273.6 | 435.4 / 504.7 | 2488.3 / 2599.1 | 2138.4 / 2307.1 | 70.2 / 73.0 | 5368.0 / 5555.1 | 0.464 | 0.400 |
| a53 | repeat | 2 | 229.5 / 272.3 | 432.0 / 513.7 | 2549.7 / 2644.4 | 2132.6 / 2352.4 | 70.1 / 73.7 | 5421.8 / 5714.6 | 0.471 | 0.391 |
| unpinned | 1 | 0 | 141.4 / 170.5 | 313.1 / 325.6 | 1527.4 / 1587.5 | 1289.2 / 1354.2 | 40.8 / 42.7 | 3314.6 / 3407.5 | 0.459 | 0.390 |
| unpinned | 1 | 1 | 141.3 / 147.5 | 313.4 / 346.1 | 1531.0 / 1598.4 | 1293.1 / 1402.3 | 40.6 / 42.9 | 3319.3 / 3435.9 | 0.460 | 0.391 |
| unpinned | 1 | 2 | 143.1 / 233.2 | 313.5 / 402.7 | 1524.5 / 1988.9 | 1311.1 / 1728.6 | 40.9 / 54.6 | 3363.5 / 4192.1 | 0.463 | 0.387 |
| unpinned | repeat | 0 | 141.1 / 148.3 | 313.6 / 331.6 | 1517.9 / 1577.5 | 1277.0 / 1372.7 | 40.9 / 42.8 | 3298.2 / 3392.2 | 0.461 | 0.388 |
| unpinned | repeat | 1 | 142.8 / 151.2 | 314.8 / 345.4 | 1489.0 / 1559.1 | 1290.0 / 1378.7 | 41.1 / 43.0 | 3293.6 / 3401.0 | 0.453 | 0.394 |
| unpinned | repeat | 2 | 143.4 / 158.0 | 312.6 / 345.9 | 1489.7 / 1546.1 | 1294.5 / 1391.5 | 40.9 / 42.9 | 3291.7 / 3404.9 | 0.453 | 0.396 |

- **The split:**
  - At every placement and in every pass, MFCC extraction takes longer than
    the inference call: 1.14–1.21× on A72 and 1.14–1.20× on A53.
  - The whole CPU front end (decode + preprocess + MFCC) takes about 60% of
    a clip's wall time.
  - At the A72 placement a clip's median latency is 2.9–3.3 ms, of which
    the inference call is 1.14–1.30 ms.
- **Placement (rule 4):**
  - A53 vs A72, and A53 vs unpinned: the pass-median ranges are disjoint for
    MFCC, the inference call, and total. A53 is slower in every stage:
    preprocess 1.4×, MFCC and the inference call ~1.65×, postprocess 1.8×.
    The call is slower too, because its CPU-side submission path runs on the
    pinned cluster.
  - A72 vs unpinned: the ranges overlap in every stage, so they are **not
    distinguished**. Unpinned extractions were also bit-identical to A72's
    and not to A53's. That is consistent with the scheduler running this
    process on the A72 cluster, but placement was not observed per call.
- **Within-placement spread:** A72's invocation 1, pass 2 ran 7–15% faster
  than its other five passes in every stage at once, decode included. That is a whole-process effect, not an MFCC or NPU effect, and its
  cause (frequency, cache, or scheduling) was not identified. Excluding it,
  A72 pass medians span 1483–1531 µs (MFCC) and 1294–1299 µs (call).
- **Inference call vs Stage 2:** the same RKNN's call median here is
  1277–1311 µs unpinned, against 1011–1023 µs in Stage 2, where precomputed
  features were fed back to back.
  - The difference (~270 µs) is consistent with the CPU front end disturbing
    the submission path (cache/TLB state, frequency/idle transitions between
    calls). This is an observation across sessions and was not isolated, so
    no pipeline-induced call cost is claimed.
  - Stage 2's statement that it is "not NPU time" applies equally here.
- **Runtime warning inside the call:** RKNNLite prints `The input[0] need
  NHWC data format, but NCHW set, the data format and data buffer will be
  changed to NHWC.` on **every** call, 2340 times here (6 × 390). The
  layout conversion and that stderr write fall inside `inference_us`.
  - **Correction to Stage 2:** its run log contains the same warning 18,540
    times (every call). Stage 2's write-up listed only the once-per-invocation
    static-shape notice.
  - Stages 2 and 3 measure the same call path. Removing the conversion (NHWC
    input, or `data_format='nhwc'`) is outside this stage.

### Claims (hedged)

1. A NumPy-only MFCC front end (`mfcc.py`) running on the RK3576's CPU
   reproduces the MLPerf Tiny TensorFlow feature pipeline within a tolerance
   derived beforehand from TensorFlow's own float32 error (atol 0.002). It
   holds on all 100 held-out clips and every extraction, on host and board,
   with a worst case of 0.07 of the tolerance. Feeding those features to the
   NPU meets Stage 2's contract L on every call.
2. On this board, with this single-threaded Python/NumPy implementation,
   **feature extraction is the largest stage of the pipeline**. MFCC takes
   1.4–1.5 ms on A72 and 2.5 ms on A53; the synchronous inference call takes
   1.1–1.3 ms and 2.1–2.2 ms. The front end as a whole is ~60% of per-clip
   wall time.
3. CPU placement changes every stage, the NPU call included. On A53 the
   pipeline takes ~1.6× as long as on A72. An unpinned process was not
   distinguished from A72-pinned in this session.
4. These are statements about one implementation (float64 NumPy with
   per-call Python overhead), one session, and 100 clips. They do not bound
   what an optimized C/NEON front end or the NPU itself could do.

### NOT measured

- **Energy at every boundary** (inference, subsystem, whole device). No proxy
  or estimate is given.
- **Streaming:** no ring buffer, overlapping windows, detection logic, or
  event latency (Stage 4).
- **Microphone acquisition:** WAVs come from storage. File reads are outside
  the timed loop and not measured (Stage 4b).
- NPU execution time, device-side timestamps, and the accepted core mask.
- Per-call CPU placement and per-call CPU frequency. Only the affinity mask
  and before/after frequency snapshots were recorded.
- Memory bandwidth, cache behavior, run-time memory footprint, and thermal
  state.
- An optimized front end (float32, C/NEON, or a DSP), and any front end
  other than `mfcc.py`.
- The cause of the A72 pass-2 speed-up, of the ~270 µs call-time difference
  from Stage 2, and of the sub-1e-14 placement-dependent feature bits.
- Zero-padded (short) clips on the board: every subset clip is a full second.

### Provenance

- **Board git state:** run metadata records `git_commit` 7892488 with
  `git_dirty=true`, as in Stage 2 (the board copy is synced by file copy).
  This stage changed no tracked file on the board. The new modules ran from
  the gitignored `results_board_kws_stage3_code/`, and their SHA256s match
  commit `48365ee` (`mfcc.py` unchanged since the pre-registration commit
  `7d73fa3`).
- **Raw evidence stays local and uncommitted:**
  - `results_board_kws_stage3_{a72,a53,unpinned}{,_repeat}/` (rows, every
    extracted feature tensor, run metadata);
  - `results_board_kws_stage3_run.log` and `results_board_kws_stage3_code/`;
  - `results_kws_stage3_host{,_repeat}/`;
  - `results_kws_stage3_analysis.json`;
  - `conversion_logs/kws_stage3_{tolerance,contract}.log`;
  - the subset, WAVs, TF float64 features, and contract under `artifacts/`.
