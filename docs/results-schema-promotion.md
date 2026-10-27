# Second backend and schema promotion — 2026-10-27 (issue #15)

Pre-registered in `docs/preregistration-schema-promotion.md` (commit f0e949e,
pushed before any measured run). Two backends ran under the same engine
(`multicontext_experiment.py`, schema `multicontext-0.3`; PRs #46, #47):
- **RKNN on the board (NPU):** #25's committed protocol, unchanged and at
  #25's seeds. Unattended, from 00:20:42Z to 00:30:48Z: 4 invocations (two
  passes of threads and processes), 16,800 requests.
- **ORT on the host container (CPU):** ONNX Runtime 1.19.2 contexts with
  profiler timestamps, threads and processes, invocation + repeat: 4
  invocations, 16,800 requests.

Every run recorded `git_commit` f0e949e with a clean tracked tree, and every
request was correct.

**Labels:**
- The ORT numbers are host CPU work, never NPU or RK3576 performance, and are
  never compared with the RKNN numbers.
- Latencies are call wall time.
- Energy, power and thermal state are NOT measured.

## Headline

**The clock-namespace convention is not promoted to schema. Three of the four
checklist items pass on real artifacts from both backends. The fourth cannot
pass in v0.1, because the engine has no non-blocking submission.** The
convention stays as documented in `docs/design-engine-interface.md`; the
remaining work is #48.

| Item | Rule | Evidence | Result |
|---|---|---|---|
| 1 | Both backends emit timestamps with unambiguous provenance | all 8 runs declare the engine clock (`clock_gettime(CLOCK_MONOTONIC)`) and a backend clock; no undeclared timestamp field; ORT emits backend timestamps (`backend_t_start_us`, `backend_dur_us`) in `ort_profiler:<context_id>` (unsynchronized); RKNN declares its backend clock unavailable | **PASS** |
| 2 | Cross-domain arithmetic prevented by metadata | every field owned by exactly one namespace in all 8 runs; the context-scoped ORT clock is declared per context; `engine.Stamp` refuses engine–backend and context–context subtraction (conformance suite) | **PASS** |
| 3 | Event boundaries survive blocking **and non-blocking** submission | blocking: threads and processes, both backends; non-blocking: **none exists** (RKNN `async_mode` is #21; ORT `run_async` unused) | **FAIL** |
| 4 | The conformance suite validates both backends' artifacts | `engine.py check --reanalyze`: 0 problems in 8 directories (4 RKNN, 4 ORT) | **PASS** |

## Predictions

| | Rule (pre-registered) | Result |
|---|---|---|
| E1 | `engine.py check --reanalyze` reports no problem in any of the 8 directories | 0 problems, **PASS** |
| E2 | Items 1, 2, 4 PASS; item 3 FAILS; promotion NO | exactly that, **PASS** |
| E3 | RKNN: core mask `unknown` in every context; backend clock `unavailable`; processes mode 21 workers, CLOCK_MONOTONIC, CPUs 4–7 | all 4 runs, **PASS** |
| E4 | ORT: core mask `rejected`; backend timestamps `accepted`, complete and in call order within each context; processes mode 21 workers, CLOCK_MONOTONIC | all 4 runs, **PASS** |

E2 was predictable from the code: item 3's failure follows from what v0.1
implements, as stated on #15 before the pre-registration. What the run tested
is that **real artifacts** from both backends meet items 1, 2 and 4. They do.

## What the second backend showed about the interface

1. **Capability negotiation separates the three cases a single flag would
   blur.**
   - **Unknown:** an RKNN core mask is applied but unverifiable (G0).
   - **Rejected:** an ORT core mask is not applicable to the CPU EP.
   - **Accepted:** ORT profiler timestamps, when requested.

   The same arm matrix ran on both backends unchanged; only the records
   differ.
2. **A backend clock can be per context.** Each ORT session's profiler has
   its own epoch, so two contexts' `backend_t_start_us` values are different
   namespaces. That is declared, and refused by `Stamp`.
   - **What a single "backend" clock would have hidden:** an engine with only
     one "backend" clock would have allowed subtracting timestamps across
     contexts, which is meaningless.
   - **Alignment:** profiler events matched warm-up + measured calls exactly
     in every context (the engine refuses anything else).
3. **The artifacts converged.** One checker validates both backends' runs, in
   both modes, including byte-exact reanalysis.

## Descriptive results (no predictions)

**Board, RKNN (a replication of #25 at the same seeds and protocol):**

| Invocation | arm 1 | arm 3 (cores 0+1) | arm 5 (control) | separate / control | #25 |
|---|---|---|---|---|---|
| p1 threads | 37.74 | 67.85 (67.8–68.3) | 47.77 | ×1.420 | ×1.368 |
| p1 processes | 37.93 | 68.87 (68.3–68.9) | 48.38 | ×1.423 | ×1.399 |
| p2 processes | 38.16 | 68.62 (68.5–68.9) | 48.44 | ×1.417 | ×1.416 |
| p2 threads | 37.65 | 64.30 (63.5–67.3) | 47.81 | ×1.345 | ×1.399 |

Medians in requests/s, with the arm-3 per-repeat range in parentheses.
- **#25 replicates:** pinned to the A72 cluster, both modes reach
  ×1.35–1.42.
- **Mode difference:** processes were steady in both passes (arm-3 spread
  ≤ 0.6 rps). Threads were steady in pass 1 (0.4 rps) but spread 3.9 rps in
  pass 2, the wider thread-mode spread #25 also saw.
- **Same verdicts:** `scripts/multicontext_modes_analyze.py` gives the same
  verdicts as in #25 (P1 PASS, P2 and P3 FAIL, P4 PASS, V PASS). They are
  descriptive here.

**Host, ORT (CPU; small CNN, ~0.1 ms calls):**
- **A/A consistency:** arms that are one condition ranged from 0.79 to 1.30
  in throughput ratio. Each context's window is only ~20 ms (200 calls of
  ~0.1 ms), so host throughput at this scale is noise. As registered, no
  timing claim is made.
- **Profiler durations:** the median `model_run` durations (83–132 µs, ORT
  profiler namespace) and the median call wall times (93–156 µs, engine
  namespace) are reported side by side. They are **not subtracted**: they
  are different clocks.

## Deviations and disclosures

- **#25's earlier board outputs** were archived on the board and on the host
  under the suffix `_25` before the run, as registered.
- **Evaluation step:** the first `engine.py promotion --out` call printed its
  verdict without leaving the report file. It was re-run with the same
  arguments, which printed the same verdict and wrote
  `results_board_multicontext_modes/promotion.json`. That is an analysis step
  over unchanged artifacts, not a run.
- **Keeper and audio:** one keeper ssh session spanned the board run. The
  user audio units were stopped before the start and restored after it. The
  status check came at 00:34:25Z, after the end.
- **No run failed; nothing was re-run.**

## Coverage — NOT measured

- NPU execution time, device timestamps, and the accepted core mask:
  **NOT measured**.
- Non-blocking submission: **not implemented**, so item 3 is untested and
  fails (#48, #21).
- ORT vs RKNN performance: not compared, by design.
- Host ORT timing: descriptive only (short windows, profiler on).
- Energy, power and thermal state: NOT measured.

## Provenance

- **Code:** branch `feature/schema-promotion` at f0e949e, both on the board
  (git bundle) and in the host container (main repository `.git` mounted
  read-only). Tracked tree clean for all 8 runs.
- **Board:** the same boot as #24, #20 and #25 (2026-10-26 19:41:43).
  - CPUs 4–7, verified per process.
  - Model and runtime: ResNet50 `0f754bf5…df120`, librknnrt 2.3.2
    `d31fc19c…738e8`.
- **Host:** `rkbase:latest` (ORT 1.19.2), small CNN `2ee37148…511fe`, input
  `16f26429…57c44`, reference `d1543895…7ec7d`.
- **Evidence:** gitignored.
  - `results_board_multicontext_modes_runs/`: board `run.json` (schema 0.3,
    with `clocks` and `capabilities`), `requests.jsonl`, `analysis.json`,
    worker logs.
  - `results_multicontext_ort_{threads,processes}{,_repeat}/`: host runs, with
    per-context ORT profile files under `logs/`.
  - `results_board_multicontext_modes/`: `promotion.json`, `report.json`,
    progress log, and audio-daemon snapshots.
- **Analysis:** `python3 scripts/engine.py check|promotion --reanalyze` (in
  `rkbase`) and `scripts/multicontext_modes_analyze.py`.
