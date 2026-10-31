# MobileNetV2 on ImageNetV2, fp16 vs int8 — 2026-10-31 (issue #38)

Pre-registered in `docs/preregistration-mobilenetv2.md` (commit 03d1e00, merged
before any board run). The board ran detached from 00:28:35Z to 00:29:57Z and,
after one registered re-run of the corpus arms, from 00:35:10Z to 00:36:06Z:
four golden invocations (fp16 and int8, each an invocation plus a repeat, 30
warm-up + 200 measured × 3 runs), four corpus invocations over the fixed
1000-image subset, and the unmodified vendor `rknn_benchmark` on each model.
Every invocation ran at `git_commit` 03d1e00 with a clean tracked tree, loaded
the registered librknnrt, and ran the registered `.rknn` SHA256 — which the
analyzer now enforces rather than assumes.

All latency is **synchronous call wall time**, never NPU execution time, and is
**not normalized to TOPS or any rating**. Accuracy is top-1 on a fixed
1000-image ImageNetV2 subset; it is not an ImageNet-validation figure. Energy,
power and thermal state are NOT measured.

## Headline

**Board fp16 reproduces the host fp32 reference exactly in accuracy — 531/1000
both — and never flipped a correct answer either way.** int8 changes 14.6% of
individual predictions yet costs **no resolvable top-1 accuracy** (52.5% vs
53.1%, exact McNemar p = 0.48) while its **runtime call is 1.67× faster**.

The registered P1 **passes for fp16 and fails for int8**, and that failure is a
specification error I made, not a board problem: the golden tolerance was
derived from the *fp16* simulator's deviation and cannot bound int8 — which the
contract document itself already said.

| | Rule (pre-registered) | Result |
|---|---|---|
| P1 | both arms within atol 0.1 / rtol 0 of the fp32 reference on all 600 calls, top-1 = 494 | **PASS (fp16)** / **FAIL (int8)** |
| P2 | board fp16 top-1 == host fp32 top-1 on ≥ 99.0% | **PASS** — 99.6% |
| P3 | \|board fp16 accuracy − 0.531\| ≤ 0.02 | **PASS** — delta 0.000 |
| P4 | exact McNemar p < 0.05, int8 the worse arm | **FAIL** — p = 0.480 |
| P5 | fp16 within each image's registered atol on ≥ 99.0%, every call | **PASS** — 99.6% |
| V | pinned SHAs, registered protocol, clean tree, one runtime, one boot | **PASS** |

## Accuracy

| Arm | Top-1 | Rate | Wilson 95% | Top-1 agreement with host fp32 |
|---|---|---|---|---|
| Host fp32 (ORT, reference) | 531/1000 | 53.1% | [50.0%, 56.2%] | — |
| **Board fp16** | **531/1000** | **53.1%** | [50.0%, 56.2%] | **996/1000 = 99.6%** |
| **Board int8** | **525/1000** | **52.5%** | [49.4%, 55.6%] | 854/1000 = 85.4% |

**fp16 flipped nothing.** Of its 4 disagreements with the host, `host_correct_board_wrong`
and `board_correct_host_wrong` are **both 0** — every disagreement was an image
where host and board were both wrong and picked different wrong classes. That is
why P3's delta is exactly 0.000 rather than merely small.

**int8 against fp16**, paired on the same images: 28 images fp16 got right and
int8 got wrong, 22 the reverse, exact two-sided McNemar **p = 0.480**. The point
estimate is −0.6 points.

Top-1 was **stable across both passes on all 1000 images** in every arm, so none
of this rests on a single pass.

## Latency, and what the vendor control separates

| Arm | Python call (corpus, median / p95) | Python call (golden, run medians) | Vendor `rknn_benchmark` avg |
|---|---|---|---|
| fp16 | 10.26 ms / 11.51 ms | 9.82 – 10.82 ms | **4.62 ms** |
| int8 | 8.21 ms / 9.84 ms | 8.32 – 8.77 ms | **2.77 ms** |

**The Python path adds a near-constant ~5.5 ms, and that overhead hides most of
int8's speedup.** Via `RKNNLite`, int8 looks 1.25× faster than fp16
(10.26 → 8.21 ms). Through the unmodified vendor binary, which has no Python in
the submission path, the ratio is **1.67×** (4.62 → 2.77 ms). Reporting only the
Python-visible number would understate quantization's latency benefit by about
two thirds of the effect. Both figures are call wall time; neither is NPU
execution time.

## Findings

1. **fp16 fidelity on the board is as good as the contract can measure.** The
   golden image's worst deviation over 600 calls was **0.0245** against a
   registered atol of 0.1 — and close to the simulator's own 0.0226, so the
   simulator predicted the board well. Per image over the corpus, 996/1000 fell
   inside that image's registered atol, and accuracy matched the host exactly.
2. **int8 costs no resolvable top-1 accuracy here, and that is a bounded
   statement, not a claim that it is free.** 52.5% vs 53.1% with p = 0.48 means
   this 1000-image subset cannot resolve a difference of this size; a real
   effect smaller than roughly a point would be invisible to it. The registered
   interpretation anticipated a P4 FAIL being a power problem — here the
   observed gap is genuinely small (−0.6 points) rather than large-but-noisy,
   so the honest reading is "unresolved and bounded small", and a sharper test
   needs more images, not a different model.
3. **int8 changes many individual answers while leaving the aggregate alone.**
   Agreement with the host fp32 top-1 drops from 99.6% (fp16) to 85.4% (int8):
   roughly one prediction in seven changes. Those changes are near-symmetric in
   correctness (28 vs 22), which is why accuracy barely moves. Anyone using
   per-image agreement as a quantization quality gate would reject this int8
   model; anyone using top-1 accuracy would accept it. Both are defensible —
   they are different questions, and this run separates them.
   The simulator predicted this too (84.0% predicted vs 85.4% measured).
4. **Python call time is the wrong instrument for comparing quantizations.**
   The ~5.5 ms host overhead is nearly identical for both models, so it
   compresses the ratio that matters. This is the #18 lesson recurring in a new
   place, and it is why the vendor control is part of the registered protocol.
5. **P1's int8 arm was mis-specified, by me.** The golden atol 0.1 is 4.43× the
   *fp16* simulator deviation; int8's worst board deviation was **1.469**, about
   15× the tolerance, and 600/600 calls failed validation in both int8 golden
   invocations. `contract()`'s own documentation already said int8 "is recorded
   ... not held to atol", so the pre-registration contradicted its own contract
   when P1 covered both arms. This is the same inconsistency the PR #62 review
   caught in the analyzer's `contract_l` — I fixed it there and missed the
   identical flaw in P1. The tolerance was **not** loosened in response; P1 is
   recorded FAIL for int8 and the int8 fidelity question is left to a properly
   derived int8 tolerance in a future registration.

## Deviations and disclosures

- **One registered re-run, for an infrastructure failure.** All four corpus
  invocations failed on the first attempt at 00:29Z: `meta_block()` hashes the
  corpus manifest for provenance and I had never shipped
  `imagenetv2_manifest.json` to the board, so each run crashed with
  `FileNotFoundError` **after** its measurement loop had finished. The missing
  file was shipped (SHA256 verified against the registered value), the failed
  attempt was archived as `*_failed_attempt1`, and the four arms were re-run at
  00:35Z. **No script changed between the two attempts** — the only difference
  is the file's presence. This is the pre-registration's one-re-run exception
  for an infrastructure reason, used once and disclosed.
- **The int8 golden invocations exited non-zero, and were *not* re-run.** They
  failed validation, which is a measured result; the re-run policy forbids
  re-running because of what was measured. Their evidence is complete (600
  samples each) and is reported above as P1's int8 FAIL.
- **An unexplained power loss of at most ~72 minutes preceded this session.**
  Two clocks are involved and they measure different things, so both are given:
  the previous boot's **last journal entry** is 2026-10-30 22:28:26Z — when the
  #44 session last touched the board — and the kernel booted at **23:40:24Z**
  (`uptime -s`), a gap of **71 min 58 s**. `journalctl --list-boots` reports the
  current boot's first entry at 23:43:41Z, about 3 minutes after kernel boot,
  which is journald starting rather than the board powering on. The outage is
  therefore **at most** ~72 minutes: power may have been lost at any point after
  the last log entry, so the gap bounds it rather than measuring it. This is the
  **second** unexplained power event in three days
  (`docs/results-resnet50-ddr.md` records one on 2026-10-29). All of this
  session's invocations ran inside the single boot that began 23:40:24Z, as
  registered, and no undervoltage, oops or thermal event appears in this boot's
  log. It remains a standing environmental caveat for unattended runs on this
  bench, and a reason the short detached batches used here are preferable to
  long ones.
- **User audio units were not stopped and no keeper session was held.** This
  experiment's pre-registration does not register audio handling (unlike KWS
  Stage 5 or #41), so this is the registered condition rather than a deviation;
  it is recorded because the background differs from #24's and #44's.
- **Governors were uncontrolled**, as registered.
- The vendor control ran 200 loops per model at core mask 0 with
  `LD_LIBRARY_PATH=/usr/lib`, which pins the 2.3.2 runtime; Debian's
  `/lib/aarch64-linux-gnu` ships a 2.3.0 the loader would otherwise prefer.
- The evidence tarball was assembled with overlapping globs, so extraction
  printed duplicate-entry warnings. No data was lost; every run directory and
  log is present and was verified after extraction.

## Coverage — NOT measured

- **NPU execution time: NOT measured.** Every latency is synchronous call wall
  time. The vendor figure excludes Python but still includes the runtime's own
  binding and scheduling.
- **No TOPS, FPS-per-watt or throughput rating is derived.** The vendor binary
  prints an FPS figure; it is reproduced above only as its own average-time
  reciprocal and is not a device rating.
- Energy, power and thermal state: **NOT measured** for this workload.
- **int8 fidelity against a properly derived int8 tolerance: NOT measured.** The
  registered atols bound fp16 only; `i8.contract_l` is deliberately `null`.
- ImageNet validation accuracy: **NOT measured**; ImageNetV2 matched-frequency
  reads lower by design.
- Accuracy beyond top-1, per-class recall, and confusion over 1000 classes from
  one image per class: not registered, not claimed.
- **int8 calibration sensitivity: NOT characterized.** One calibration subset by
  the committed rule; the effect of a different subset or size is unmeasured.
- Device-side core execution and the accepted core mask (G0): **NOT measured**;
  masks are requested values.
- Why int8's changed predictions are near-symmetric in correctness: not
  investigated.

## Provenance

- **Code:** `main` at 03d1e00 on host and board (synced by git bundle over scp),
  board tracked tree clean for every invocation (`git_dirty: false` recorded by
  each).
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`, Python 3.11, one boot (2026-10-30 23:40:24Z), load
  average 0.13 before the batch. Governors uncontrolled.
- **Models and runtime:** fp16 `artifacts/mobilenetv2_rk3576.rknn` SHA256
  `36af7838…d72b2`; int8 `artifacts/mobilenetv2_i8_rk3576.rknn` SHA256
  `a943fa37…f71ac`; both equal to the pre-registered values and **enforced** by
  the analyzer. Input `a7b697c2…19efa`, reference `e4b8d660…23943b`, corpus
  `eval_inputs.npy` `76d6de64…5dbaa`, manifest `a998bfb8…2e891e` — all verified
  on the board after transfer. librknnrt 2.3.2 (429f97ae6b) at
  `/usr/lib/librknnrt.so` SHA256 `d31fc19c…738e8`, driver 0.9.8, uniform across
  every invocation. Converted with rknn-toolkit2 2.3.2, deliberately not 2.5.0,
  to match the board runtime.
- **Corpus:** ImageNetV2 matched-frequency, HF `vaishaal/ImageNetV2` (MIT) at
  dataset revision `d626240b…`, archive SHA256 `f0c37fdf…ca7c`; 1000-image
  evaluation subset and disjoint 200-image int8 calibration subset by the
  committed rule in `scripts/mobilenetv2_corpus.py`.
- **Evidence:** gitignored, pulled to the host.
  `results_board_mobilenetv2_golden_{fp16,i8}{,_repeat}/` (`rknn_summary.json`,
  `rknn_samples.jsonl`), `results_board_mobilenetv2_{fp16,i8}{,_repeat}/`
  (`run.json`, `rows.jsonl`), `results_board_mobilenetv2/` (progress log, vendor
  logs), the archived `*_failed_attempt1` logs, and
  `results_mobilenetv2_analysis.json`.
- **Analysis:** `scripts/mobilenetv2_eval.py --mode analyze` (stdlib, registered
  constants in its header) run in the pinned container `rkbase:latest`
  (`sha256:ecd5df33…c4a00`, linux/amd64). It verified the contract artifacts and
  each arm's model SHA256 before computing anything.
