# MLPerf Tiny KWS — Stage 2: fixed corpus, accuracy with a confidence interval (issue #3)

Stage 1 (`docs/results-kws-stage1.md`) showed that the rk3576 NPU's fp16
execution of the softmax-stripped DS-CNN meets a logits-level contract
(contract L) on one stored input with an unknown label. Stage 2 moves that to
a fixed, labeled corpus: MLPerf Tiny's `kws01` list of 1000 Speech Commands v2
test clips. The decisive measurement is top-1 accuracy for host fp32, board
fp16, and board int8 on the identical corpus, with binomial confidence
intervals and per-class confusion. Contract L is applied per clip, and
contract P gets its first independent test.

This document is committed in two steps, as in Stage 1:

1. **Pre-registration** (this section through "Board protocol"): the corpus,
   the variants, the per-clip contracts, the decision rules, and every
   measured artifact's SHA256. It was committed and pushed **before** any
   Stage 2 board call.
2. **Board outcome** (appended afterwards). A failing contract is reported as
   a finding. Contracts and tolerances are not adjusted after board data has
   been seen.

**Result (2026-10-21):** pre-registration commit `4776543`, pushed before the
board run.

| | Top-1 accuracy | Wilson 95% | Top-1 agreement with host | Paired vs host (exact McNemar) |
|---|---|---|---|---|
| host fp32 (ORT) | **919 / 1000** | [90.04%, 93.44%] | — | — |
| board fp16 (logits) | **919 / 1000** | [90.04%, 93.44%] | 1000 / 1000 [99.62%, 100%] | 0 vs 0 discordant, p = 1 |
| board int8 (logits) | **914 / 1000** | [89.50%, 92.98%] | 993 / 1000 [98.56%, 99.66%] | 5 host-right/int8-wrong vs 0, p = 0.0625: **not different** under rule 2 |
| board fp16 (softmax, Stage 0 model) | 919 / 1000 | [90.04%, 93.44%] | 1000 / 1000 | 0 vs 0, p = 1 |

- **Contract L PASSED on all 1000 clips.** Each clip got 6 calls, and every
  call met its pre-registered atol_i. The worst clip used 0.57 of its atol
  (median 0.22). The board fp16 confusion matrix is identical to the host's,
  cell for cell.
- **Contract P FAILED its first independent test.**
  - Only **349 of 1000 clips** (Wilson [32.0%, 37.9%]) stay within
    max(2⁻¹⁴, ulp₁₆(p)) on every element.
  - All 651 failures are element-bound violations, up to 23× the bound.
    None is a top-1-only failure.
  - Stage 1's pass was a retrodiction on a saturated input, and it does not
    generalize. The post-hoc diagnosis is below.
- **int8:** the 5-clip deficit against host is not significant under the
  pre-registered test. The int8 interval contains host's point estimate.
  Board int8 and the int8 simulator agree on top-1 for 992 of 1000 clips.
- Every variant was **deterministic**: all 6 calls of every clip returned
  bit-identical outputs.

## Pre-registration

### Corpus: the kws01 list

| Item | Pin |
|---|---|
| List | mlcommons/tiny v1.1 (`360bf095…a669`, same commit as Stage 0) `benchmark/evaluation/datasets/kws01/y_labels.csv`: 1000 rows `tst_NNNNNN_<Label>_<k>.bin, 12, k`, SHA256 `6cb3709762d53fe64eb00eaf4a75796248bb3c1386f1d1f93ccdb07b071e9698` |
| How upstream made it | `make_bin_files.py`: the **first 1000 examples** of the TFDS `speech_commands` test split, as `tfds.load` yields them, MFCC features quantized to int8. The repository holds only `y_labels.csv` (index and label), not the clips |
| Upstream int8 features | eembc/energyrunner `cf7c2f2634608a7c0ea7458ab7cb3379f2863424` `datasets/kws01/*.bin` (490 B each). Digest of all 1000 in list order: `c2e5f02def82726f5c49dfe85c311c52f295ad68561f6bae89931fdadaaedc73`. Used only as a cross-check |
| Speech Commands v2 test archive | `speech_commands_test_set_v0.02.tar.gz`, 112,563,277 B, SHA256 `cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df` (4890 WAVs) |
| Speech Commands v2 main archive | `speech_commands_v0.02.tar.gz`, 2,428,923,189 B, SHA256 `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58` (calibration only) |

Both archive pins come from TFDS's own `speech_commands/checksums.tsv`. The
canonical `download.tensorflow.org` URLs were live, so no mirror was used. The
downloads ran in the `rkbase` container (`kws_corpus.py --stage fetch`), and
every later stage re-checks size and SHA256.

**Rebuilding the list.** TFDS writes the test split sorted by
md5(salt = `"test"` + example key `<folder>_<file>`) into 4 shards, with
boundaries at round(n·i/4). It reads them back through tf.data interleave with
cycle 16 and block 16. `kws_corpus.tfds_read_order()` rebuilds that order from
the archive without TFDS. Its first 1000 clips match upstream's labels in
**1000 of 1000 rows**, in order (`--stage features` refuses any mismatch). The
first hypothesis, hash order without the shard interleave, matched only the
first 16 rows. The shard count is inferred from the data, not documented
upstream. The bins cross-check below confirms the clip identities
independently.

**Features, generated once.** The MFCC branch of upstream `get_dataset.py`
(`is_training=False`) runs as TensorFlow ops in `rkbase-kws` (TF 2.15.1,
`TF_ENABLE_ONEDNN_OPTS=0`), as a graph function:
- Scale by x / max(x). Upstream uses max, not max |x|.
- Zero-pad to 16000 samples; the fixed 2-sample pad-and-slice is an identity.
- STFT with a 480-sample Hann window, stride 320, FFT 512; magnitude.
- 40 mel bins over 20–4000 Hz, log(mel + 1e-6), DCT, first 10 coefficients.
- Result: 49 × 10, stored NCHW `(1000, 1, 49, 10)` float32.

**Cross-check against upstream's int8 bins.** Quantizing our features with
make_bin_files.py's own rule, np.array(x / 0.5847029 + 83, dtype=int8),
reproduces upstream's bins:
- 488,632 of 490,000 elements are byte-identical (99.72%), and all 490,000
  are within 1 LSB.
- 919 of 1000 clips match exactly, and all 1000 are within 1 LSB.
- Where int8 can represent the value, our float features differ from the
  dequantized bins by at most 0.585 (1.0 LSB).

The 1-LSB differences are consistent with float round-off at truncation
boundaries between our TF run and upstream's. The int8 range is also visible
in the data:
- 679 elements (all coefficient 0, near-silent frames) lie below it and
  saturate.
- 17 lie above it. Upstream's cast wraps those to large negative values, and
  ours wraps identically.

The float features used here keep the original values.

| Corpus output (artifacts, never committed) | SHA256 |
|---|---|
| `artifacts/kws_corpus/test_features.npy` (1000 × 1 × 49 × 10 float32, NCHW) | `b64e5a59dc97d5b8ca56b8478c2e96f73ae2bff0e0e63e93e781d1b3742f204b` |
| `artifacts/kws_corpus/test_clips.csv` (index, TFDS key, archive path, label, kws01 name, WAV SHA256) | `59f99a0330ec5b6dacd3a47a3959c267697b71dbc02ef0860a91cdb2629dd889` |
| 1000 extracted WAVs (`artifacts/kws_corpus/wav/`): SHA256 of their per-file SHA256 list | `56447c944d0cd2af8e8d5a151b961c0e7bb2f8b25d5f55133c3b7057e1691f74` |
| `artifacts/kws_corpus/kws_corpus_manifest.json` | `7df6b7377cf4a08ea13fcbcfc57c5e2f8a80ae8842e4d927c363e8edef6ae1b5` |

Class counts (upstream's own split, not balanced): down 92, go 92, left 81,
no 89, off 70, on 84, right 75, stop 78, up 84, yes 89, silence 80,
unknown 86.

**Reproducibility:** two full regenerations of features, clip list, WAVs,
calibration set, and manifest were byte-identical. Features computed with
oneDNN enabled were also bit-identical.

### Variants

| Variant | Artifact | Correctness |
|---|---|---|
| **fp16 logits** | Stage 1's measured `kws_logits_rk3576.rknn` `d8f1bd2e…2249` (unquantized; fp16 lowering, softmax stripped) | Contract L per clip (decisive) |
| **fp16 softmax** | Stage 0's measured `kws_rk3576.rknn` `b6dd92fb…92c3` | Contract P per clip (first independent test) |
| **int8 logits** | **new** `kws_logits_i8_rk3576.rknn` `3bea77fc…a3ab` | Accuracy and agreement only (see decision rule 5) |

**int8 conversion** (`make kws-i8`): `convert_rknn.py --dataset` sets
`do_quantization=True`, on the Stage 1 softmax-stripped ONNX (`f54e2f32…`).
rknn-toolkit2 2.3.2's quantization `config()` is left at its defaults; only
the target (rk3576) is set.
- **Calibration set:** drawn from the **train** split only. The split is
  defined as TFDS defines it: not on `validation_list.txt` or
  `testing_list.txt`, with `running_tap.wav` excluded. Silence comes from the
  `_background_noise_` 1-s segments at 0.5-s steps.
  - 10 clips per class, 120 in total, drawn by `RandomState(2)` over each
    class's sorted candidates. This mirrors upstream `mk_cal_set.py` (10 per
    class, seed 2), which draws from the validation split instead.
  - Candidate pool: 2948–3228 per word, 668 silence segments, 54,074 unknown.
  - None of the clips is on `testing_list.txt`, and none comes from the test
    archive.
  - Selection hashes:

| Calibration file | SHA256 |
|---|---|
| `calibration_dataset.txt` | `66d05ba09aef1d9f3af49e38017bec68d79be46562f380206e06c3138b41f416` |
| `calibration_clips.csv` | `7a8658af8a2a3db3e04956c425c5ac881dc87d52464f01a35573a3905b4e4395` |
| The 120 `.npy` files, concatenated | `e9426862dcbdf3ee159c5e1c07bd8d99ed34858e368fa9f9c3b08fa2f6037a91` |

- **Warnings** (full log: `conversion_logs/convert_kws_logits_i8.log`, kept
  local):
  - mean/std default to 0/1.
  - Input and output dtypes were changed from float32 to **int8**. RKNNLite
    therefore quantizes the float input on the CPU and dequantizes the output.
  - 4 `qtype ... set to float16 by default` warnings on three internal
    tensors (`tempMC11_input`, `tempMC11_weight`, and `logits_mm_tp_rs_i1`
    twice).
- **Op plan:** 13 compute ops, all INT8 on the NPU. Only the input and output
  operators are on the CPU. This is the compiler's plan, not an observation
  of execution.
- **Reported memory:** 65.4 KB weights and 16.8 KB internal, against
  87 KB and 33.6 KB for the fp16 logits model.
- **Reproducibility:** a second build from identical inputs gave
  `6c9ce61b…b34d`, not `3bea77fc…`. The RKNN export is not byte-reproducible,
  as for the fp16 builds. The measured file's SHA is the record. The
  quantized simulator's outputs over the corpus did reproduce exactly across
  two builds.
- **Not recorded:** the per-tensor quantization parameters, including the
  input scale and zero point.

### Host fp32 reference (`make kws-corpus-host`, `rkbase` `sha256:ecd5df33…4a00`)

ORT 1.19.2 CPU, single-threaded, over all 1000 clips, for both the logits
model (`f54e2f32…`) and the softmax model (`561e8982…`).
- **Accuracy: 919 / 1000 = 91.9%, Wilson 95% [90.04%, 93.44%].** Upstream
  reports ~92% for the float model on the full 4890-clip test set. That is
  context, not a gate.
- **Strip fidelity on every clip:** a float64 softmax of the logits model
  reproduces the softmax model within 1.95e-7, with top-1 identical on all
  1000 clips. Stage 1 showed this on one input.
- Reference files:
  - `host_logits.npy`: `785da7a660e96e2b9936993c2988f8fb3e2c2dddcce527811aecfc4410d92b8d`
  - `host_probs.npy`: `1e24ce04b6ba5b8e0790aee05f4342cfb5bce26e180a71074afda3d61dde7ee0`

### Contract L per clip (decisive for fp16)

Stage 1's derivation, unchanged, applied to each clip i against that clip's
ORT fp32 reference logits (`corpus_eval.clip_tolerance`):
- scale_i = max(rk3576 simulator deviation_i, half an fp16 ULP at the clip's
  largest |logit|);
- **atol_i** = 4 × scale_i, rounded up to one significant figure; rtol = 0.

The simulator is built exactly as `convert_rknn.py` builds. As in Stage 1, it
is a scale, not a bound.

| atol_i | 0.008 | 0.01 | 0.02 | 0.03 | 0.04 | 0.05 | 0.06 | 0.07 | 0.08 | 0.09 |
|---|---|---|---|---|---|---|---|---|---|---|
| clips | 2 | 1 | 22 | 148 | 319 | 294 | 142 | 56 | 13 | 3 |

- In 977 clips the simulator sets the scale; in 23, the fp16 floor does.
- atol_i stays under 25% of the clip's peak |logit| for every clip.
- The simulator's top-1 matches the reference on all 1000 clips.
- Near-tie clips, where the reference top-1 margin is ≤ 2·atol_i so a
  ranking swap inside the numeric contract is possible: **61, 420, 563, 730,
  846**.
- Contract file: `artifacts/kws_stage2_contract.json`, SHA256
  `275c4be1f2f8d3eff62dea3932e371066542ca6d0c13ab0c8fa98b3a3f0e7858`. It
  embeds every per-clip value and the SHA256 of every input:
  - simulator fp16 logits `16b42224…9f80`;
  - simulator int8 logits `8e5fd508…86d0`.
  - Two derivations gave byte-identical per-clip values.

**A clip passes contract L** only if every board call on it (2 invocations ×
3 passes) is finite, has 12 elements, is within atol_i of the reference
(rtol 0), and has the reference's top-1.

### Contract P: its first independent test

Unchanged from Stage 1. Every element of the fp16 softmax output must lie
within max(2⁻¹⁴, ulp₁₆(p)) of the ORT fp32 probability p, and top-1 must
match (`fp16_output_stage.check_fp16_softmax`). It applies to the Stage 0
artifact on every call of every clip.

In Stage 1, P was a retrodiction: its one input's board output had been seen
before P was written. None of these 1000 clips' board outputs has been seen.
Failures are reported in two groups: element-bound violations, and top-1-only
failures.

### Simulator predictions (registered before the board run, not gates)

| | Top-1 accuracy | Wilson 95% | vs host top-1 |
|---|---|---|---|
| host fp32 (ORT) | 919 / 1000 | [90.04%, 93.44%] | — |
| simulator fp16 | 919 / 1000 | [90.04%, 93.44%] | 1000 / 1000 agree |
| simulator int8 | 914 / 1000 | [89.50%, 92.98%] | 986 / 1000 agree; 8 host-right/int8-wrong, 3 reverse; exact McNemar p = 0.227 |

### Decision rules (fixed now)

1. **Identity.** `corpus_eval.py --mode analyze` accepts a board run only if
   its `features_sha256` and `model_sha256` equal the pins above. Each
   variant gets 2 independent invocations × 3 passes over all 1000 clips, with
   30 discarded warm-up calls per pass.
2. **Accuracy.** Top-1 against the kws01 labels for host fp32, board fp16
   (logits), board int8, and the board fp16 softmax model.
   - Each is reported as k/1000 with a 95% Wilson interval, from the first
     call of each clip.
   - Host and board are paired on identical clips. A board accuracy is called
     **different from host** only if the exact McNemar test on the discordant
     pairs gives p < 0.05.
   - Overlapping intervals are never reported as a single-number difference.
3. **Agreement.** Board top-1 vs host top-1 is reported per variant, with a
   Wilson interval. Every disagreeing clip is listed by index and clip id for
   later analysis.
4. **Contract L** (fp16 logits) holds on the corpus only if **all 1000 clips**
   pass. Otherwise the pass rate (Wilson) is reported with every failing clip
   id. Failures are split into numeric failures and top-1-only failures, and
   top-1-only failures on the near-tie clips above are marked as such.
5. **int8 has no numeric contract in this stage.** Stage 1's derivation is an
   fp16 output model, and an int8 contract would need its own derivation. Its
   decisive quantities are accuracy and host agreement. The logits error vs
   host and the agreement with the int8 simulator's top-1 are descriptive.
6. **Contract P** holds on the corpus only if all 1000 clips pass. Otherwise
   it is reported as a finding: the pass rate, the element-bound vs top-1-only
   split, and the failing ids. It is not revised.
7. **Determinism and latency are secondary.** Whether outputs are identical
   across all 6 calls of each clip is reported. Inference-call wall time per
   pass (median, p95) is synchronous call wall time, not NPU time. No latency
   comparison between variants is claimed beyond the per-pass medians.

### Measured artifacts (pre-registered)

| Artifact | SHA256 |
|---|---|
| `kws_logits_rk3576.rknn` (fp16 logits, Stage 1, on the board) | `d8f1bd2ea97822fd1d607ccbaef220150bc826a740fbc4ca3111189a2b3f2249` |
| `kws_rk3576.rknn` (fp16 softmax, Stage 0, on the board) | `b6dd92fba7ee3d2158596708dafb5a085e831a1a2e2df31d80c9e259521a92c3` |
| `kws_logits_i8_rk3576.rknn` (int8 logits, 193,227 B, new) | `3bea77fc4274f462e1cc8bc93789983812f9a4d49b92d11f40af8f9052fba3ab` |
| `test_features.npy` | `b64e5a59dc97d5b8ca56b8478c2e96f73ae2bff0e0e63e93e781d1b3742f204b` |
| `kws_stage2_contract.json` | `275c4be1f2f8d3eff62dea3932e371066542ca6d0c13ab0c8fa98b3a3f0e7858` |

The ONNX models, input, and references from Stages 0–1 were regenerated in
this branch (`make kws`, `make kws-logits`) byte-identically to their recorded
SHA256s.

### Board protocol

The board is exclusive (`pgrep -f benchmark` / `pgrep -f corpus` empty) and
runs librknnrt 2.3.2 from `/usr/lib`.
- The board copy's git tree is not modified. The four modules this stage
  needs and the board copy lacks go in the gitignored
  `results_board_kws_stage2_code/`, and run with `PYTHONPATH=scripts`:
  `corpus_eval.py`, `fp16_output_stage.py`, `prepare_kws.py`, and
  `simulator_tolerance.py`.
- Its tracked `benchmark.py` (MD5 `cb38f5c2…6ed8`) and `probe_output.py`
  (`3fa60de1…948b`) are identical to this branch's.
- `test_features.npy` and the int8 RKNN are copied to `artifacts/`, and their
  SHA256s are verified on the board before any call.

```
for v in fp16 i8 softmax fp16_repeat i8_repeat softmax_repeat:   # detached, nohup
    corpus_eval.py --mode run --backend rknn --model <variant rknn> \
        --features artifacts/kws_corpus/test_features.npy --passes 3 --warmup 30 \
        --out results_board_kws_stage2_<v>
```

Host side: the result directories are pulled, then `make kws-corpus-analyze`
(in `rkbase`) computes every statistic from the raw rows.

## Board outcome

Run 2026-10-21 17:17:56–17:18:27 UTC on the exclusive board (`pgrep` empty,
load average 0.01 at start) as one detached script
(`results_board_kws_stage2_code/stage2_board.sh`, SHA256 `468e7f5a…1c05`).
The order was fp16 → int8 → softmax → fp16 repeat → int8 repeat → softmax
repeat.
- On the board, every invocation recorded:
  - `runtime_library` `/usr/lib/librknnrt.so`, SHA256
    `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`
    (2.3.2);
  - the pinned model and features SHA256s, which `analyze` re-checks;
  - `script_sha256` `d83a8cf1…28cd`, equal to this branch's
    `scripts/corpus_eval.py` at the pre-registration commit.
- Run log warnings: only RKNNLite's static-shape notice, `query
  RKNN_QUERY_INPUT_DYNAMIC_RANGE`, once per invocation.
- Analysis: `make kws-corpus-analyze` in `rkbase` produced
  `results_kws_stage2_analysis.json` (SHA256 `91c45b88…34cc`), computing every
  statistic from the raw rows.

### Accuracy and agreement

Host fp32 and board fp16 classify all 1000 clips identically. Their shared
confusion matrix (rows: true label; bold: correct):

| true \ pred | down | go | left | no | off | on | right | stop | up | yes | silence | unknown | recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| down | **80** | 2 | · | 2 | · | · | · | · | · | · | · | 8 | 80/92 |
| go | 1 | **83** | · | 2 | · | · | · | · | 1 | · | · | 5 | 83/92 |
| left | · | · | **74** | · | · | · | · | · | · | 1 | · | 6 | 74/81 |
| no | 1 | 3 | · | **81** | · | · | · | · | · | · | · | 4 | 81/89 |
| off | · | 1 | · | · | **63** | 2 | · | · | · | · | · | 4 | 63/70 |
| on | 1 | · | · | · | 3 | **72** | · | · | 2 | · | · | 6 | 72/84 |
| right | · | · | · | · | · | · | **68** | · | · | · | · | 7 | 68/75 |
| stop | · | · | · | · | · | · | · | **75** | 1 | · | · | 2 | 75/78 |
| up | · | 1 | · | · | · | 1 | · | 1 | **77** | · | · | 4 | 77/84 |
| yes | · | · | 1 | · | · | · | · | · | 1 | **82** | · | 5 | 82/89 |
| silence | · | · | · | · | · | · | · | · | · | · | **80** | · | 80/80 |
| unknown | · | · | · | · | · | 1 | · | · | 1 | · | · | **84** | 84/86 |

- 51 of the 81 errors are keywords classified as "unknown".
- Per-class recall intervals are wide: for example, 63/70 "off" has Wilson
  [80.8%, 95.1%]. Per-class differences are not claimed.

**int8 vs host:** the int8 matrix differs from the one above in 7 clips,
with recall down by one in down, off, on, up, and silence. These are all
the host/int8 top-1 disagreements, listed for later analysis (index, clip
id, label: host → int8):

| index | clip id | label | host | int8 | host top-1 margin (logits) |
|---|---|---|---|---|---|
| 596 | `no_91b03183_nohash_0.wav` | no | go | unknown | 0.112 |
| 718 | `up_5c8af87a_nohash_1.wav` | up | up | go | 0.375 |
| 730 | `off_5e3dde6b_nohash_2.wav` | off | off | unknown | 0.035 |
| 784 | `on_44260689_nohash_0.wav` | on | on | unknown | 0.083 |
| 834 | `_silence__3513.wav` | silence | silence | unknown | 0.150 |
| 840 | `on_91b03183_nohash_1.wav` | on | up | off | 0.086 |
| 879 | `down_5828dfa2_nohash_0.wav` | down | down | on | 0.655 |

- **Pattern of the disagreements:**
  - Host was correct in 5 of the 7 and wrong in 2 (596, 840, where both were
    wrong differently).
  - Six of the seven host margins are under 0.4 logits, against int8 logit
    errors with median 0.55 and p95 0.98 (max 1.75). This is consistent with
    quantization error flipping near-ties.
- **Prediction vs outcome:** the int8 simulator predicted 914/1000 with 14
  disagreements; the board gave 914/1000 with 7.
  - Equal accuracy does not mean equal clips: board and simulator top-1
    agree on 992 of 1000.
  - The board did not reproduce the simulator's int8 outputs.
- **Claim:** board int8 accuracy and host fp32 accuracy are not shown to
  differ (p = 0.0625, intervals overlap). No single-number accuracy cost of
  int8 is reported.

### Contract L per clip: passed

- **Pass:** all 6000 calls (1000 clips × 2 invocations × 3 passes) were
  finite, had 12 elements, had the reference's top-1, and were within their
  clip's atol_i.
  - Max error/atol_i per clip: median 0.22, p95 0.35, max 0.57.
  - None of the 5 near-tie clips swapped.
- **Board vs simulator** (descriptive; the simulator is a scale, not a bound):
  - 6930 of 12,000 logits are bit-identical to the simulator's, and 5 clips
    match on all 12. The largest difference is 0.0156, two fp16 ULPs at
    |logit| ∈ [8, 16).
  - On **281 clips** the board deviates from the reference more than the
    simulator does, by up to **2.6×**. The 4× margin in the derivation
    absorbed this.
  - Stage 1 saw the board stay within the simulator's scale on its one
    input; that does not hold in general.
- **Determinism:** fp16 outputs were bit-identical across all 6 calls of
  every clip.

### Contract P: failed its first independent test

As pre-registered, the result stands and P is not revised.
- **349 / 1000 clips** pass. 1130 of 12,000 elements violate
  max(2⁻¹⁴, ulp₁₆(p)), by up to 23× (median worst-element ratio 1.44, p95
  7.7).
- There are no top-1 failures: the softmax model's top-1 matches host on all
  1000 clips.

**Post-hoc diagnosis.** This was written after seeing the data
(`corpus_eval.softmax_output_post_hoc`). It describes the failure and does
not change the verdict.

| Reference probability p | elements | violations |
|---|---|---|
| p < 2⁻¹⁴ | 7616 | **0** |
| 2⁻¹⁴ ≤ p < 0.01 | 2670 | 109 |
| 0.01 ≤ p < 0.5 | 740 | 515 |
| p ≥ 0.5 | 974 | 506 |

- **Where the violations are:** all of them are normal-range probabilities.
  Their relative errors are small: median 0.22%, max 4.0%. One fp16 ULP is
  only 0.05–0.1% relative for p ∈ [0.5, 1).
- **What P left out:** P bounds only the *representation* of the output. It
  takes the fp32 probability as the softmax input, and so ignores the fp16
  computation upstream of the softmax. The fp16 logits of the same graph
  deviate by up to 0.025 here. Through softmax, that becomes up to ~5%
  relative, far beyond one ULP. Every clip (1000/1000) lies within the
  envelope that contract L already implies, |out − p| ≤ p·(e^{2·atol_i} − 1)
  + max(2⁻¹⁴, ulp₁₆(p)).
- **Why Stage 1's retrodiction held:** on Stage 1's input, the peak was 0.99995
  and every other class was below 2⁻¹⁴, where P's allowance is absolute and
  generous. A saturated input cannot expose the upstream error.
- **Against the board's own logits:** measured against the float64 softmax of
  the board's fp16 logits, P's bound holds on 549 clips, with the worst
  element at 2.6×. Those logits come from the separately built logits RKNN,
  so this does not isolate the softmax op.
- **Peak bias:** the peak output is below p in 951 of 1000 clips. The median
  is −1.0 fp16 ULP, with the 5th–95th percentile range [−2.5, −0.03] ULPs.
  This generalizes Stage 1's "one step below" from one input.
- **Behavior below the minimum normal, which corrects Stage 1:** Stage 1 saw
  every sub-normal probability output as exactly 2⁻¹⁴. On the corpus, that
  floor is **all-or-nothing per clip and tracks saturation**:
  - 359 clips floor every such element to 2⁻¹⁴;
  - 577 clips return fp16 **subnormals** (3844 elements);
  - no clip does both, and no output is zero.
  - The floored clips are 359 of the 367 whose peak probability exceeds
    0.999.
  - The two groups' peak ranges meet at ≈ 0.9991: the lowest floored peak is
    0.99906, the highest non-floored one 0.99910.
  - The mechanism is not identified. A data-dependent path in the output
    stage, such as a different normalization once the peak rounds into the
    top fp16 steps below 1.0, would be consistent with this, but was not
    observed.
- **Implication for later stages:** an fp16 softmax-output contract must
  include the upstream logit error. The obvious candidate is L's envelope.
  It would need to be pre-registered on new data before it counts as a test.
  Contract L remains the decisive correctness contract.

### Latency (secondary; per pass, µs)

`benchmark.timed_iteration` per clip; `inference_us` is synchronous call
wall time, not NPU time.

| Variant | Invocation | Pass | inference median | p95 | max | total median |
|---|---|---|---|---|---|---|
| fp16 logits | 1 | 0 / 1 / 2 | 1010.8 / 1011.6 / 1017.6 | 1187.4 / 1141.3 / 1165.1 | 36537.7 / 1948.9 / 5048.1 | 1067.0 / 1067.9 / 1073.3 |
| fp16 logits | repeat | 0 / 1 / 2 | 1022.3 / 1022.3 / 1023.0 | 1146.5 / 1151.1 / 1149.7 | 36480.3 / 4316.3 / 5439.4 | 1080.3 / 1080.3 / 1081.5 |
| int8 logits | 1 | 0 / 1 / 2 | 984.1 / 990.8 / 986.3 | 1094.8 / 1115.7 / 1095.6 | 35800.8 / 5015.3 / 4543.7 | 1040.0 / 1047.2 / 1043.5 |
| int8 logits | repeat | 0 / 1 / 2 | 994.4 / 1001.6 / 976.8 | 1124.0 / 1132.6 / 1099.7 | 36310.2 / 1844.4 / 131896.7 | 1051.2 / 1060.1 / 1033.6 |
| fp16 softmax | 1 | 0 / 1 / 2 | 1247.6 / 1237.6 / 1237.4 | 1412.2 / 1401.3 / 1429.7 | 36673.4 / 2134.6 / 5236.8 | 1307.0 / 1296.2 / 1296.3 |
| fp16 softmax | repeat | 0 / 1 / 2 | 1191.6 / 1052.4 / 1141.3 | 1385.2 / 1324.2 / 1340.6 | 36541.5 / 68500.9 / 4959.5 | 1247.5 / 1107.1 / 1196.3 |

- **Pass medians:**
  - fp16 logits: 1010.8–1023.0 µs;
  - int8: 976.8–1001.6 µs;
  - softmax model: 1052.4–1247.6 µs.
  - The softmax model's repeat invocation drifted down by up to 195 µs from
    its first.
- **Comparison (hedged):** int8's medians sit 9–46 µs below fp16's,
  interleaved in the same session. That is under 5% of call time and no
  larger than the softmax model's own spread between invocations. No
  int8-vs-fp16 speed difference is claimed.
- **Stage 1 comparison:** the fp16 logits medians on this corpus are about
  90–120 µs below Stage 1's on its one stored input (1110–1130 µs), for the
  identical artifact. That is invocation- and session-level variation of the
  kind seen before. It is not an input effect, which was not tested.
- **Outlier:** every invocation, for every model, has a 35.8–36.7 ms call
  at **pass 0, clip 735**. It is the invocation's maximum except in two
  invocations, whose maxima were single calls of 68.5 ms and 131.9 ms.
  Tying to a call count rather than to elapsed time suggests a harness-side
  event, for example Python's cyclic garbage collector as the row list
  grows. That was not identified.

### Claims (hedged)

1. On MLPerf Tiny's kws01 corpus (1000 clips), the rk3576 NPU's fp16
   execution of the DS-CNN gives the same top-1 as ONNX Runtime fp32 on
   **every clip**: 919/1000 = 91.9%, Wilson 95% [90.0%, 93.4%]. Its logits
   meet the per-clip contract L fixed before the run on every call.
2. The int8 model (train-split calibration, rknn-toolkit2 defaults) scored
   914/1000 [89.5%, 93.0%] and agreed with host on 993 clips. Its difference
   from host is not significant (exact McNemar p = 0.0625). This is one
   calibration draw and one RKNN build.
3. Contract P's per-element fp16 output bound does not hold on unsaturated
   inputs (349/1000 clips). It left out the upstream fp16 logit error. The
   output stage's min-normal floor appears only on saturated clips (peak
   ≳ 0.999); elsewhere it emits subnormals.
4. Host and board accuracy are statements about this 1000-clip subset. The
   ~92% upstream figure is for the full 4890-clip test split.

### NOT measured

- **Energy at every boundary** (inference, subsystem, whole device). No proxy
  or estimate is given.
- **Audio and feature stages:** feature extraction on the board, MFCC timing,
  and any streaming, ring-buffer, or detection logic. The corpus enters as
  precomputed features (Stages 3–4).
- NPU execution time, device-side timestamps, the accepted core mask, per-op
  timing, CPU frequency, thread placement, memory bandwidth, run-time memory
  footprint, and thermal state.
- The int8 model's quantization parameters (input scale and zero point
  included). Also not measured: its sensitivity to the calibration draw or
  size, and the runtime's CPU-side input quantization cost, which is inside
  the call.
- Clips outside kws01: the remaining 3890 test clips, noise, and real
  microphone audio.
- The cause of the clip-735 outlier and of the softmax output stage's
  floor/subnormal switch.

### Provenance

- **Board git state:** run metadata records `git_commit` 7892488 with
  `git_dirty=true`. The board copy is synced by file copy, and its tracked
  `benchmark.py` and `probe_output.py` already differed from that commit
  before this stage. This stage changed no tracked file on the board. The
  new modules ran from the gitignored `results_board_kws_stage2_code/`, and
  their SHA256s match this branch's pre-registration commit `4776543`.
- **Host steps** ran in pinned containers:
  - `rkbase` `sha256:ecd5df33…4a00`: host runs, analysis;
  - `rkbase-kws` `sha256:febc2ed0…44e1`: features;
  - `rkbase-convert` `sha256:d57d19fe…e7ad`: int8 conversion, simulator.
- **Raw evidence stays local and uncommitted:**
  - `results_board_kws_stage2_{fp16,i8,softmax}{,_repeat}/` (rows and run
    metadata);
  - `results_board_kws_stage2_run.log` and
    `results_board_kws_stage2_code/`;
  - `results_kws_stage2_host_{logits,softmax}/`;
  - `results_kws_stage2_analysis.json`;
  - `conversion_logs/{convert_kws_logits_i8,kws_stage2_contract}.log`;
  - the corpus under `artifacts/`.
