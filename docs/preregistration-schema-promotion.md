# Pre-registration: second backend and schema promotion (issue #15)

Committed and pushed before any measured run. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed run is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, committed addendum.

## Question and scope

#15 asks for two things:
- a second backend under the same experiment engine;
- promotion of the clock-namespace metadata convention
  (`docs/design-engine-interface.md`) to frozen schema, but **only if every
  item** of its checklist passes.

The engine is `multicontext_experiment.py` at schema `multicontext-0.3`
(PRs #46, #47). This run produces real artifacts from both backends and
evaluates the checklist over them, with `python3 scripts/engine.py promotion`:
1. both backends emit timestamps with unambiguous provenance;
2. cross-domain arithmetic is prevented by metadata;
3. event boundaries survive blocking and non-blocking submission;
4. the conformance suite validates both backends' artifacts.

**Labels:**
- **The ORT backend runs on the host CPU.** Its numbers are never NPU or
  RK3576 performance, and are never compared with the RKNN numbers.
- **Timing:** latencies are synchronous call wall time.
- **Not measured:** energy, power and thermal state.

## Runs

**RKNN, board (NPU).**
- **Protocol:** `scripts/multicontext_modes_board.sh run-all`, **unchanged**.
  This is #25's committed protocol, run at the commit that adds this file:
  - both execution modes, in two passes;
  - the ResNet50 5-arm matrix, 30 warm-up + 200 requests × 3 repeats;
  - everything pinned to CPUs 4–7;
  - the same seeds (25010, 25011, 25021, 25020), so the arm orders repeat #25's.
- **Before the run:** #25's board outputs are archived on the board by
  renaming them with the suffix `_25` (`results_board_multicontext_modes*`).
- **Conditions as before:** the same boot (2026-10-26 19:41:43), user audio
  units stopped under one keeper ssh session, no ssh during the run, tracked
  tree clean.
- **Model and runtime:** model `0f754bf5…df120`, input `e912d821…a394c`,
  reference `d1ea19f0…c405e`, atol 0.06, rtol 0. librknnrt 2.3.2
  `d31fc19c…738e8`.

**ORT, host container (CPU).**
- **Engine:** `rkbase:latest` (ORT 1.19.2), `multicontext_experiment.py
  --backend ort --backend-timestamps`, threads and processes.
- **Invocations:** each mode once plus an independent repeat, 4 invocations.
  - Default protocol: 30 warm-up + 200 requests × 3 repeats.
  - Seeds 15010 / 15020 (threads) and 15011 / 15021 (processes); atol = rtol
    = 1e-5.
- **Workload:** the deterministic small CNN from `make model`:
  `artifacts/small_cnn.onnx` `2ee37148…511fe`, input `16f26429…57c44`,
  reference `d1543895…7ec7d`.
- **Provenance:** git is read through the main repository's `.git`, mounted
  read-only, and outputs go to gitignored `results_multicontext_ort_*`
  directories, so each run records a clean tree.
- **Timing not used:** the host was under heavy unrelated load (load average
  ~16) during development, and the profiler is on. Host timing is reported
  descriptively only, never as a measurand.

## Predictions

Evaluated over the 4 board and 4 host run directories.

- **E1, conformance:** `python3 scripts/engine.py check --reanalyze` reports no
  problem in any of the 8 directories (in `rkbase`).
- **E2, the checklist** (`engine.py promotion --reanalyze`):
  - items 1, 2 and 4 PASS;
  - item 3 FAILS, because v0.1 implements no non-blocking submission
    (RKNN `async_mode` is #21, deferred; ORT `run_async` is unused);
  - so promotion is **NO**, and the convention stays documented, not schema.
- **E3, RKNN declarations** (per run, from the report's `runs`):
  - `core_mask_status` is `["unknown"]`, and `backend_clock_sync` is
    `unavailable`;
  - in processes mode: 21 workers, all `clock_gettime(CLOCK_MONOTONIC)`, all
    on `[4, 5, 6, 7]`.
- **E4, ORT declarations:**
  - `core_mask_status` is `["rejected"]`, `backend_timestamps_status` is
    `["accepted"]`, and `backend_times_complete_and_ordered` is true;
  - in processes mode: 21 workers, all `clock_gettime(CLOCK_MONOTONIC)`.

**Descriptive only (no prediction):**
- **Board:** separate/control ratios per mode. A replication of #25 at the
  same seeds and protocol, analysed by `scripts/multicontext_modes_analyze.py`.
- **Host:** ORT A/A consistency and the profiler `model_run` durations, in
  their own namespace.

## Disclosures: what was seen before this file

- **Engine tests:** the engine was exercised in the container with fake and
  real (ORT) backends while it was developed (tests, smokes).
  - A 50-request ORT smoke gave A/A ratios between 0.86 and 2.19. Short windows
    on a loaded host make them noise, which is why no timing prediction is
    registered for ORT.
- **Expected verdict:** the checklist outcome predicted in E2 follows from
  what v0.1 implements (item 3) and was stated on #15 before this file. The
  run tests whether real artifacts from both backends satisfy items 1, 2 and 4.
- **Existing artifacts:** #25's board artifacts (schema 0.2) already pass the
  conformance checker. They predate the `clocks` / `capabilities` blocks, so
  they are not used for E1–E4.

## Coverage — NOT measured

- NPU execution time, device timestamps, and the accepted core mask:
  **NOT measured**.
- Non-blocking submission: not implemented, so not measured.
- Any comparison of the ORT (host CPU) and RKNN (board NPU) numbers: not made.
- Energy, power and thermal state: NOT measured.
