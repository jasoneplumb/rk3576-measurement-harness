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
