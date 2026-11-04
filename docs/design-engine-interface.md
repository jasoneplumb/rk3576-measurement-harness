# Design: portable engine interface and result schema v0.1 (issue #14)

This document specifies the backend lifecycle, capability negotiation,
request states, clock namespaces, submission modes, output contract and
artifacts that every experiment engine in this repository follows. It is the
backend layer under the task-adapter contract in
[`design-workload-suite.md`](design-workload-suite.md). The adapter owns
preprocessing, decoding and task metrics; this layer owns submission, clocks,
capability negotiation and returning outputs.

**Status.**
- **Implemented as v0.1:** the output contract, clock namespaces and the
  cross-domain guard, the capability record, request states, and artifact
  conformance (`scripts/engine.py`, `infer_all` on both backends,
  `tests/test_engine_conformance.py`).
- **Recorded by the engine:** `multicontext_experiment.py` (schema
  `multicontext-0.3`) writes the `clocks` and `capabilities` blocks into
  `run.json`. It runs ORT contexts as a second backend (`--backend ort`, #15),
  with optional ORT-profiler timestamps in their own namespace
  (`--backend-timestamps`).
- **Non-blocking submission (#48):** implemented for ORT (`--nonblocking`,
  `session.run_async`, schema `multicontext-0.5`). RKNN contexts submit
  blocking only: RKNNLite 2.3.2's `async_mode` is a no-op (#21,
  `docs/results-rknn-async-mode.md`).
- **Frozen schema (#48):** the clock-namespace metadata is frozen schema as of
  `multicontext-0.5`. #15's promotion checklist passed in full
  (`docs/results-nonblocking-promotion.md`). Changing the `clocks` block's
  form needs a schema version bump.

## Findings that shaped this design

The three experiments run just before this design changed what the interface
must record.

| Finding | Design consequence |
|---|---|
| #24: the submitting thread's CPU cluster sets ResNet50's call time (A72 ~26 ms, A53 ~34 ms), and DDR devfreq can shift it ~7 ms | CPU placement is a negotiated capability (requested, then verified). Per-call placement and frequency are provenance, read outside the timed region (`benchmark.py --record-placement`) |
| #20: a CPU memory-bound co-runner slows the NPU call ×1.09 and itself ×0.83 | Co-located load is part of a run's conditions. Engines record what else ran (background lifetimes, DDR level), and "memory bandwidth" is labelled as the interaction actually measured |
| #25: under pinning, thread mode reaches ×1.37–1.40 separate/control, within ~3% of process mode; #17's unpinned ×1.15 fits placement | The submission mode is configuration and is recorded per run. Comparisons across modes are made only at the same verified placement. The engine refuses runs whose contexts load different runtimes |
| G0 (#13): RKNN silently substitutes unsupported core masks, and the accepted mask is not queryable | Capability negotiation records requested and accepted separately. An unverifiable acceptance is **unknown**, never assumed accepted |

## Lifecycle

```
initialize → prepare → submit → wait → collect → close
```

| Step | Meaning | `OrtBackend` | `RknnBackend` |
|---|---|---|---|
| initialize | load the runtime and model; negotiate capabilities | `InferenceSession(...)`, 1 intra/inter-op thread | `load_rknn` + `init_runtime(core_mask)` |
| prepare | make the input contiguous and typed (task adapter) | caller (`np.array(x, copy=True, dtype=float32, order='C')`) | same |
| submit | hand one request to the runtime | `session.run` start | `RKNNLite.inference` start |
| wait | until the runtime finishes it | inside `session.run` | inside `inference` |
| collect | take **every** output | `infer_all` | `infer_all` |
| close | release the runtime | no-op | `release()` |

**Blocking submission** (both backends; the default): submit, wait and collect
are one synchronous call. The engine timestamps the call's start and return in the
engine namespace (`t_submit_ns`, `t_complete_ns`).
- **Never fabricate device events:** these boundaries are host call
  boundaries. No step may present them as device events, and none fabricates
  a device start or end from them.
- **Labels:** `latency_us` is synchronous call wall time, never accelerator
  execution time.

**Non-blocking submission** (#48; ORT only, `--nonblocking`): the handoff
returns before completion, which is observed separately. One request is in
flight per context. Every boundary is an engine-namespace integer ns:
- `t_submit_ns` just before the handoff (`session.run_async`);
- `t_submit_return_ns` when the handoff call returns (≥ `t_submit_ns`);
- `t_complete_ns` when completion is **observed**: stamped first thing in
  the runtime's callback, on its pool thread;
- `t_collected_ns` when the submitting thread has taken the output
  (≥ `t_complete_ns`).

Completion may precede the handoff's return (the callback can run first), so
that order is not required. `latency_us` stays `t_complete − t_submit`. As
for blocking, none of these is a device event and none is derived from
them. ORT 1.19.2 refuses `RunAsync` with one intra-op thread, so a
non-blocking context runs two: a negotiated capability, and non-blocking
latencies are **not comparable** with blocking (one-thread) runs.

## Request states

```
created → prepared → submitted → completed → collected
   │          │           │            │
   └──────────┴───────────┴────────────┴──→ error         (terminal)
   └──────────┴──→ cancelled                              (terminal; not after submit)
```

`engine.advance(state, new)` enforces these transitions.
- **Collected rows:** a row in `requests.jsonl` is a request that reached
  *collected*.
- **Failed validation:** it is still *collected*, with `correct: false`. That
  row is evidence; it is never dropped.
- **Worker exception:** the request ends in *error*. The engine aborts the arm
  and writes no partial evidence, as both engines already do.
- **Cancellation:** the engine never cancels; *cancelled* stays reachable
  only before submit, and no path takes it yet.

## Capability negotiation

Each capability is recorded as `engine.capability(name, requested, accepted)`.
Its status is one of four:

| Status | Meaning |
|---|---|
| accepted | the backend reported the value, or the engine verified it |
| rejected | not supported or not applicable; the request was not applied |
| unknown | applied, but the runtime offers no way to verify what it accepted |
| not_requested | left at the backend's default |

A capability the runtime does not report is **unknown, never assumed**. A
missing measurement is null with a reason, never zero.

| Capability | RKNN (RKNNLite 2.3.2) | ORT (1.19.2, CPU EP) |
|---|---|---|
| NPU core mask | requested → **unknown** (silent substitution, no accepted-mask query, G0) | requested → **rejected** (not applicable) |
| CPU affinity (`--cpus`) | accepted, verified via `Cpus_allowed_list` | accepted, verified |
| Intra-op threads | not exposed | accepted: 1; **2 when non-blocking** (ORT 1.19.2 refuses `RunAsync` with no pool thread beyond the caller) |
| Submission: blocking thread | accepted | accepted |
| Submission: worker process (#25) | accepted | accepted |
| Submission: non-blocking | **rejected**: `async_mode` sets `RKNN_FLAG_ASYNC_MASK` but `rknn_run` is always called blocking, so every call returns its own frame (no-op, #21); `--nonblocking` is refused | accepted: `run_async`, one request in flight per context (#48) |
| Engine timestamps | accepted (CLOCK_MONOTONIC) | accepted |
| Backend timestamps | **unavailable** (RKNNLite exposes none; `--backend-timestamps` is refused) | accepted when requested: the ORT profiler's `model_run` events, in a per-context namespace |
| Output names | not exposed (`None`) | accepted |
| Zero-copy | unknown; recorded only if observed | unknown |

## Clock namespaces

- **engine:** `time.perf_counter_ns`.
  - On Linux that is `clock_gettime(CLOCK_MONOTONIC)`, asserted per worker
    process in process mode, so it is one namespace across processes on one
    host. Unit ns. Fields `t_submit_ns`, `t_complete_ns`; non-blocking runs
    add `t_submit_return_ns` and `t_collected_ns`.
  - The handoff proposed `CLOCK_MONOTONIC_RAW`. v0.1 keeps `CLOCK_MONOTONIC`,
    because all recorded evidence uses it and NTP slewing is irrelevant at the
    seconds-long windows measured. A future change would be a new namespace,
    not a silent swap.
- **backend:** optional, and declared by the backend that reports it, with:
  - `namespace` (e.g. `ort_profiler`), `unit`, and its domain and epoch;
  - `sync`: how it relates to the engine clock (`unsynchronized` unless a
    mapping is measured);
  - the `fields` it owns, named `backend_t_*_<unit>`.
- **No cross-domain subtraction.** `engine.Stamp` refuses arithmetic between
  namespaces, or units, with `CrossDomainError`.
- **Every timestamp field belongs to exactly one namespace.** The conformance
  checker fails a run whose rows carry an undeclared timestamp field, or a
  field declared in two namespaces.
- **Self-reported times are not engine timestamps.** For example, the vendor
  binary's `rknn_run` times (#18, #20) or STREAM's kernel times (#20) stay in
  their own named namespace, as those results already do.

**`run.json` declaration (frozen schema as of `multicontext-0.5`):**
```json
"clocks": {
  "engine":  {"namespace": "engine", "source": "time.perf_counter_ns",
              "implementation": "clock_gettime(CLOCK_MONOTONIC)", "unit": "ns",
              "sync": "reference", "fields": ["t_submit_ns", "t_complete_ns"]},
  "backend": {"namespace": "...", "unit": "...", "sync": "unsynchronized", "fields": ["backend_t_..."]}
}
```

**ORT example.** With `--backend ort --backend-timestamps`, the backend
clock is declared as:
- namespace `ort_profiler:<context_id>`, with `scope: context`;
- epoch: each `InferenceSession`'s profiling start;
- unit µs, sync `unsynchronized`;
- fields `backend_t_start_us` and `backend_dur_us`.

Each context's session has its own epoch, so even two contexts' backend
timestamps are different namespaces.
- **Alignment:** profiler events are mapped onto rows in call order, and only
  when their count is exactly warm-up + measured calls.
- **Analysis:** the analysis reports backend durations in that namespace, and
  never combined with engine time.

**Older runs:** multicontext runs before schema `multicontext-0.3` declare only
`"clock": "time.perf_counter_ns"`. The checker reads that as the engine
declaration for the two `t_*_ns` fields and nothing else.

## Submission modes

| Mode | Engine | Isolation | Recorded as |
|---|---|---|---|
| blocking thread | `multicontext_experiment.py` (default), `benchmark.py` | contexts share one interpreter | `execution_mode: threads` |
| worker process | `multicontext_experiment.py --processes` (#25) | one interpreter + runtime per context; stdin barrier start; shards merged by the parent | `execution_mode: processes`, per-worker pid / clock / affinity / runtime |
| non-blocking | `multicontext_experiment.py --nonblocking` (ORT; either execution mode, #48) | as the execution mode | `submission: nonblocking`, `inflight_per_context: 1`, the extra boundaries |

**Submission is orthogonal to the execution mode:** threads and processes say
where a context runs; `configuration.submission` says how each request is
handed off. The worker process only moves the call into another interpreter.

**Placement:** a mode comparison is valid only at the same verified placement
(#25).

## Output contract

- **`infer_all(x)`** returns every output of one call as `engine.OutputTensor`
  tuples (index, name, shape, dtype, data), in the runtime's order.
- **`infer(x)`** stays the single-output path that every existing caller uses.
  It returns the output of a single-output model and **raises
  `MultipleOutputsError`** otherwise. Silently taking `outputs[0]` is
  impossible.
- **Cost:** the guard is one length check inside the call boundary, on the
  order of 0.1 µs against host calls of ≥ 60 µs. That is a negligible but
  real addition to `inference_us`, disclosed here.
- **Unblocked workloads:** detection, segmentation and ASR (#37's P2–P5) must
  use `infer_all`.

## Artifacts

| File | Content | Producer |
|---|---|---|
| `run.json` | configuration (arms, masks, counts, seed, execution mode), provenance (git commit + dirty, host, resolved packages, model/input/reference SHA256, loaded runtime path + SHA256), clocks, CPU affinity, per-worker records, coverage map with `NOT measured` entries | engine |
| `requests.jsonl` | one row per collected request: arm, repeat, context id, seq, engine timestamps, latency, validation (correct, finite, shape_ok, max_abs_error) | engine (process mode: merged worker shards) |
| `analysis.json` | derived metrics, a pure function of the rows and the configuration | engine; reproducible by `--reanalyze` |

**Conformance** (`python3 scripts/engine.py check [--reanalyze] DIR ...`)
requires:
- **`run.json`:** the provenance keys, a clean tree, a coverage map with a
  NOT entry, and a valid clock declaration.
- **Rows:**
  - every row carries the row keys;
  - engine timestamps are integer ns with `t_complete_ns ≥ t_submit_ns`;
  - `latency_us = (t_complete − t_submit) / 1000`;
  - no undeclared timestamp field;
  - `correct: true` only with `finite` and `shape_ok`.
- **Completeness:** every (arm, repeat) present, each context's seq exactly
  `0..n−1`, and the requested number of contexts per arm.
- **Reproducibility:** with `--reanalyze`, `analysis.json` must be
  reproducible from the rows.

**Applied to recorded evidence:**
- **#25 board runs** (`multicontext-0.2`): 4 of 4 conform, including
  reanalysis.
- **#17's two runs:** they fail on exactly one recorded fact. Their
  `git_dirty` is true (stale board copy, disclosed in
  `docs/results-multicontext-resnet50.md`).

**Manifest:** the suite manifest fields of #37 (upstream commit, dataset and
preprocessing hashes, tensor layouts, requested core mask) belong in
`run.json` when a task adapter lands. There is one schema, not two.

## Schema promotion (#15)

The clock-namespace metadata becomes frozen schema only when **every** item of
#15's checklist passes:
1. both backends emit timestamps with unambiguous provenance;
2. cross-domain arithmetic is prevented by metadata;
3. event boundaries survive blocking and non-blocking submission;
4. the conformance suite passes on both backends' artifacts.

#15 evaluates the checklist with ORT contexts as the second backend under the
same engine.

**Outcome.**
- **#49 (2026-10-27):** items 1, 2 and 4 passed; item 3 failed, because no
  non-blocking submission existed. The metadata stayed a convention.
- **#48 (2026-11-04, pre-registered in
  `docs/preregistration-nonblocking-promotion.md`):** after ORT non-blocking
  submission landed (#87), all four items passed over twelve run directories:
  #49's RKNN and ORT blocking runs plus four ORT non-blocking runs.
  `promote: YES`. Item 3 is met by **one** non-blocking backend, ORT. RKNN
  submits blocking only, because RKNNLite's `async_mode` is a no-op (#21).

**What is frozen** is the form of the `clocks` block:
- each clock's `namespace`, `unit`, `sync` and `fields`, plus `scope` where a
  clock is per context;
- the rule that every timestamp field belongs to exactly one declared
  namespace;
- the engine namespace's fields, including the non-blocking boundaries.

A later change to any of these is a new schema version, never a silent edit.

## Not in v0.1

- Non-blocking submission on RKNN. RKNNLite's `async_mode` is a no-op (#21);
  real non-blocking needs the C API (`rknn_run` with `non_block=1`, then
  `rknn_wait`), which would be a new backend.
- More than one request in flight per context, and cancellation.
- Backend-namespace timestamps from RKNN (RKNNLite exposes none).
- Zero-copy observation.
- A task adapter: MobileNetV2 (#38) is its first user.
- Device-side timestamps. RKNNLite exposes none, and none is fabricated.
