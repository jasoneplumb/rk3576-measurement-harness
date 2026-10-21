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
