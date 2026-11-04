# Pre-registration: schema promotion with a non-blocking backend (issues #48, #15)

**DRAFT — not registered, awaiting owner adjudication.** Nothing here binds any
run until this file is merged. Once merged, the rules are fixed; a change would
need a new, committed addendum. A result outside a prediction is a finding,
never a cue to adjust the protocol.

## Question and scope

#15's checklist (`docs/design-engine-interface.md`, "Schema promotion") decides
whether the engine's clock-namespace metadata becomes frozen schema. Its
evaluation (`docs/results-schema-promotion.md`, #49) passed items 1, 2 and 4 on
real artifacts of both backends and **failed item 3**, *"event boundaries survive
blocking and non-blocking submission"*, because the engine had no non-blocking
submission. #48 asked for one, and said: *"Once one non-blocking backend
conforms, re-run `engine.py promotion` over both backends' artifacts."*

PR #87 (`d33036a`) added it, for ORT: `--nonblocking` submits through
`session.run_async`, one request in flight per context, with four
engine-namespace boundaries per request (`t_submit_ns`, `t_submit_return_ns`,
`t_complete_ns` observed in the callback, `t_collected_ns`), conformance rules
for them, and an item 3 that requires a **conforming** run of each submission
kind.

**The question, as this protocol answers it:** run under #49's exact ORT
protocol with `--nonblocking` added, do real non-blocking artifacts conform, and
does `engine.py promotion` over them **and** #49's eight existing runs pass all
four items?

- **Host-only.** The new runs are ORT CPU contexts in the pinned container
  (`rkbase:latest`). No board time. #49's four RKNN board runs are reused as
  recorded, unchanged.
- **No timing claim.** Non-blocking contexts run 2 intra-op threads (ORT 1.19.2
  refuses `RunAsync` with one), so their latencies are **not comparable** with
  #49's blocking runs, and none is compared. Host ORT numbers are never NPU or
  RK3576 performance.
- **RKNN non-blocking is out of scope** (`async_mode`, #21). Item 3 is satisfied
  by one non-blocking backend, as #48 specified; the results document must say
  so, not imply both backends submit non-blocking.

## Protocol

Four invocations of `scripts/multicontext_experiment.py`, #49's ORT protocol
exactly, plus `--nonblocking`:

```
--backend ort --nonblocking --backend-timestamps
--model artifacts/small_cnn.onnx --input artifacts/input.npy --reference artifacts/reference.npy
--atol 1e-05 --rtol 1e-05 --requests 200 --warmup 30 --repeats 3
```

| Run | Execution mode | Seed | Output |
|---|---|---|---|
| invocation | threads | 15030 | `results_multicontext_ort_nb_threads/` |
| invocation | processes (`--processes`) | 15031 | `results_multicontext_ort_nb_processes/` |
| repeat | threads | 15040 | `results_multicontext_ort_nb_threads_repeat/` |
| repeat | processes | 15041 | `results_multicontext_ort_nb_processes_repeat/` |

#49 used seeds 15010/15011 and 15020/15021; these follow the same pattern with
fresh arm orders. Artifact SHA256s are #49's: model `2ee37148…511fe`, input
`16f26429…57c44`, reference `d1543895…7ec7d`.

**Execution.** From a clean detached worktree at the commit that registers this
file, in `rkbase:latest`, with the main repository's `.git` mounted read-only
(so `git_commit` resolves and `git_dirty` is recorded) and `artifacts/` mounted
read-only. Each run records its commit and dirty flag; a dirty run fails N2 (conformance requires a clean tree).

**Evaluation.** In the same container, over the twelve directories (#49's four
RKNN board runs, #49's four ORT blocking runs, these four):

```
python3 scripts/engine.py check --reanalyze <12 dirs>
python3 scripts/engine.py promotion --reanalyze --out promotion.json <12 dirs>
```

## Predictions

- **N1, the runs complete and validate:** all four invocations exit 0, every
  request `correct: true` (the engine refuses otherwise).
- **N2, conformance:** `engine.py check --reanalyze` reports **0 problems** in all
  **12** directories. For the new runs this includes the non-blocking boundary
  rules: every row carries all four boundaries as integer ns, with
  `t_submit_return_ns ≥ t_submit_ns` and `t_collected_ns ≥ t_complete_ns`.
- **N3, promotion:** items 1, 2, 3 and 4 **all PASS**, and `promote: YES`.
  Item 3's detail shows a conforming run of each kind: blocking from #49,
  non-blocking from these runs.
- **N4, non-blocking declarations, every new run:** schema `multicontext-0.5`;
  `configuration.submission: nonblocking`, `inflight_per_context: 1`; the engine
  clock declares the four fields; every context records `submission` accepted
  `run_async` and `intra_op_threads` accepted 2; core mask `rejected`. Processes
  mode: 21 workers per run, all `clock_gettime(CLOCK_MONOTONIC)`.
- **N5, the backend namespace survives `run_async`:** in every context of every
  new run, ORT profiler times are present on every row and in call order
  (`backend_times_complete_and_ordered: true`).

**Reported, not predicted:** per run, the medians of `t_submit_return − t_submit`,
`t_complete − t_submit` and `t_collected − t_complete` (engine namespace,
descriptive only), and the count of rows whose completion preceded the
handoff's return. No comparison with blocking runs.

## Interpretation (fixed now)

- **`promote: YES` (N3 PASS):** the clock-namespace metadata becomes **frozen
  schema** as of schema `multicontext-0.5`. The design doc's status changes from
  "Not frozen … a convention" to "frozen", naming this evaluation; any later
  change to the `clocks` block's form (`namespace`, `unit`, `sync`, `fields`,
  `scope`, the one-owner rule) needs a schema version bump. #48 and #15 close.
- **`promote: NO`:** the failing item is a finding; the convention stays a
  convention, and the results document says which item failed and why.
- **N1 or N2 failing** is a defect in the new mode or its artifacts: reported,
  and the promotion verdict is reported but **not acted on** until it is
  resolved.

## Disclosures: what was seen before this file

- **All of #49** (`docs/results-schema-promotion.md`) and its pre-registration.
- **#87's development runs**, not data: smoke runs of `--nonblocking` (Identity
  model, 8 requests, both modes) conformed, and promotion over ORT-only
  directories passed item 3 while failing items 1 and 4 (no RKNN run); #87's
  tests pass all four items over a fake-runtime RKNN run plus ORT runs.
- **A prior check of #49's eight directories under the merged engine
  (`d33036a`):** `engine.py check --reanalyze` 0 problems; `promotion` items 1, 2,
  4 PASS, item 3 FAIL, `promote: NO` — unchanged from #49.
- **ORT 1.19.2's `run_async` probe** (#87): refused at one intra-op thread;
  at two, the handoff returned in ~36 µs and completion arrived on another
  thread at ~137 µs, outputs bit-identical to `session.run`.

## Coverage — NOT measured

- **NPU, RK3576 and device timing: NOT measured.** ORT CPU contexts on the host.
- **RKNN non-blocking submission: NOT implemented** (#21).
- **More than one request in flight per context, and cancellation: NOT
  implemented.**
- **Non-blocking vs blocking latency: NOT compared** (2 vs 1 intra-op threads).
- **Energy, power and thermal state: NOT measured.**
