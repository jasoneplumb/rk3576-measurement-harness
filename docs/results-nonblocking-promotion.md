# Schema promotion with a non-blocking backend — 2026-11-04 (issues #48, #15)

Pre-registered in `docs/preregistration-nonblocking-promotion.md` (#88,
`31e82a5`), registered on owner adjudication and merged before any run. The
engine feature it evaluates is #87 (`d33036a`): non-blocking submission for ORT
through `session.run_async`.

Four ORT runs ran on the host container under #49's exact protocol plus
`--nonblocking`: threads and processes, an invocation and a repeat, 4,200
requests each, **every request correct**. `engine.py check` and `promotion`
then ran over twelve run directories: #49's four RKNN board runs and four ORT
blocking runs, unchanged, plus these four.

**Labels.** ORT numbers are host CPU work, never NPU or RK3576 performance.
Non-blocking contexts run 2 intra-op threads, so their latencies are **not
compared** with any blocking run. Energy, power and thermal state are NOT
measured.

## Headline

**All four checklist items pass, so the clock-namespace metadata is promoted to
frozen schema as of `multicontext-0.5`.** Item 3, the one #49 could not pass, is
now met by a conforming non-blocking run.

| Item | Rule | Evidence | Result |
|---|---|---|---|
| 1 | Both backends emit timestamps with unambiguous provenance | all 12 runs declare the engine clock and a backend clock; no undeclared field; ORT profiler times present | **PASS** |
| 2 | Cross-domain arithmetic prevented by metadata | every field owned by exactly one namespace in all 12; per-context ORT clock declared per context | **PASS** |
| 3 | Event boundaries survive blocking **and non-blocking** submission | conforming blocking runs (RKNN and ORT, #49) and conforming non-blocking runs (ORT, here) | **PASS** |
| 4 | Conformance on both backends' artifacts | `engine.py check --reanalyze`: **0 problems in 12 directories** | **PASS** |

**Scope of item 3, as registered:** it is met by **one** non-blocking backend,
ORT. RKNN submits blocking only; its `async_mode` is unexplored (#21). Item 3's
detail records exactly that:

> **Later finding (2026-11-04, #21):** RKNNLite 2.3.2's `async_mode` turned
> out to be a no-op: `rknn_run` is always called blocking
> (`docs/results-rknn-async-mode.md`). RKNN non-blocking submission is now
> **rejected**, not unexplored. Neither this promotion nor the frozen schema
> changes.

| Backend | Execution mode / submission kinds present |
|---|---|
| ORT | threads/blocking, processes/blocking, threads/nonblocking, processes/nonblocking |
| RKNN | threads/blocking, processes/blocking |

## Predictions

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| N1 | All four invocations complete; every request correct | 4 × 4,200 requests, all correct | **PASS** |
| N2 | `engine.py check --reanalyze`: 0 problems in all 12 directories, incl. the non-blocking boundary rules | 0 problems | **PASS** |
| N3 | Items 1–4 all PASS; `promote: YES` | all PASS; `YES`; item 3 conforming = {blocking: true, nonblocking: true} | **PASS** |
| N4 | Non-blocking declarations in every new run | schema `multicontext-0.5`; `submission: nonblocking`; `inflight_per_context: 1`; engine fields `t_submit_ns`, `t_complete_ns`, `t_submit_return_ns`, `t_collected_ns`; every context: `submission` accepted `run_async`, `intra_op_threads` accepted 2, core mask `rejected`; processes mode 21 workers, all `clock_gettime(CLOCK_MONOTONIC)` | **PASS** |
| N5 | ORT profiler times survive `run_async`: present on every row, in call order | `backend_times_complete_and_ordered: true` in all four runs | **PASS** |

## Registered consequence, applied

As fixed in the pre-registration, `promote: YES` makes the clock-namespace
metadata **frozen schema as of `multicontext-0.5`**:

- **`docs/design-engine-interface.md`**: the status line, the `run.json`
  declaration heading and the Schema promotion section now say "frozen", naming
  this evaluation and what is frozen.
- **What is frozen** is the form of the `clocks` block:
  - each clock's `namespace`, `unit`, `sync` and `fields`, with `scope` for
    per-context clocks;
  - the one-owner rule for every timestamp field;
  - the engine namespace's fields, including the non-blocking boundaries.

  A later change to any of these is a new schema version.
- **#48 and #15 close.**

## The non-blocking boundaries (descriptive, registered as not predicted)

Medians per run, engine namespace (host `CLOCK_MONOTONIC`), n = 4,200 requests
each.

| Run | Handoff returned (`t_submit_return − t_submit`) | Completion observed (`t_complete − t_submit`) | Collected after completion (`t_collected − t_complete`) |
|---|---|---|---|
| threads | 30.7 µs | 202.8 µs | 129.5 µs |
| processes | 32.9 µs | 187.8 µs | 123.6 µs |
| threads, repeat | 31.7 µs | 217.5 µs | 120.9 µs |
| processes, repeat | 34.9 µs | 203.1 µs | 127.6 µs |

- **The handoff is genuinely non-blocking:** `run_async` returns in about a
  sixth of the time to completion.
- **Completion never preceded the handoff's return:** 0 of 16,800 requests.
  The conformance rules allow it, so this is an observation, not a rule.
- **"Completed" and "collected" are distinct events:** the submitting thread
  takes the output ~121–130 µs after the callback observed completion. That is
  the wake-up and hand-back cost on this host, and it is why the engine records
  both.
- None of these is a device event, and none is compared with blocking
  latencies.

## Deviations and disclosures

- **No deviation from the registered protocol.** All four runs and the
  evaluation ran once, from a clean detached worktree at `31e82a5` in
  `rkbase:latest`, with the main repository's `.git` and `artifacts/` mounted
  read-only. Every new run recorded `git_commit` `31e82a5…` with
  `git_dirty: false`.
- **The evaluation report was written on the first call**
  (`results_multicontext_ort_nb_promotion/promotion.json`).
- **#49's eight directories were reused as recorded.** A prior check under the
  merged engine, disclosed in the pre-registration, had already shown them
  conforming with item 3 failing.

## Coverage — NOT measured

- **NPU, RK3576 and device timing: NOT measured.** ORT CPU contexts on the host.
- **RKNN non-blocking submission: NOT implemented** (#21; later found to be a
  no-op in RKNNLite, `docs/results-rknn-async-mode.md`). The frozen schema
  does not imply both backends submit non-blocking.
- **More than one request in flight per context, and cancellation: NOT
  implemented.**
- **Non-blocking vs blocking latency: NOT compared** (2 vs 1 intra-op threads).
- **Energy, power and thermal state: NOT measured.**

## Provenance

- **Code:** registered commit `31e82a5` (engine from #87, `d33036a`), host tracked
  tree clean for every run.
- **Container:** `rkbase:latest`
  (`sha256:ecd5df33c90a6100f1220d223432ee0c8239dd2f8d2ad71b6230ca11835c4a00`),
  ONNX Runtime 1.19.2.
- **Artifacts (same as #49):** model `artifacts/small_cnn.onnx`
  `2ee37148…511fe`; input `16f26429…57c44`; reference `d1543895…7ec7d`;
  `--atol 1e-05 --rtol 1e-05`.
- **Protocol:** `--backend ort --nonblocking --backend-timestamps --requests 200
  --warmup 30 --repeats 3`, seeds 15030 (threads), 15031 (processes), 15040
  (threads repeat), 15041 (processes repeat).
- **Evidence** (gitignored): `results_multicontext_ort_nb_{threads,processes}{,_repeat}/`
  (`run.json`, `requests.jsonl`, `analysis.json`, per-context ORT profiles and
  process-mode worker logs), and `results_multicontext_ort_nb_promotion/`
  (`promotion.json`, `evaluation.log`). #49's directories are as listed in
  `docs/results-schema-promotion.md`.
- **Analysis:** `python3 scripts/engine.py check --reanalyze` and
  `promotion --reanalyze --out`, in `rkbase:latest`.
