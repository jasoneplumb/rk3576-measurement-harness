# Multi-context NPU overlap experiment — 2026-10-21 (issues #12, #13)

Research question (handoff G3): can independent RKNN contexts requested on
distinct RK3576 NPU cores overlap in device execution? **For this workload,
no device-side core parallelism is observable.** All quantities below are
host-observed; none are device-side evidence.

## Setup

- Board: ROCK 4D (RK3576, 2 NPU cores), librknnrt 2.3.2, driver 0.9.8,
  rknn-toolkit-lite2 2.3.2; model `small_cnn_rk3576.rknn` (fp16, ~1 ms/call).
- `scripts/multicontext_experiment.py`: 5 arms × 3 repeats in randomized
  order (seed 20261020), 30 warm-up + 200 measured requests per context per
  arm execution, one RKNNLite context per worker thread, barrier-released.
  7 context-streams per repeat × 200 × 3 repeats = 4200 validated requests,
  zero failures (atol=2e-3 as justified).
- Outputs `run.json` / `requests.jsonl` / `analysis.json`;
  `--reanalyze` reproduces the analysis from raw requests.

## G0 findings (API verification, 2026-10-20)

- RK3576 accepts core masks AUTO, 0, 1, 0_1. Constants for a third core
  exist in the generic package but the runtime **silently substitutes** them
  (warning only, ret=0): requested ≠ accepted, and no API exposes the
  accepted mask. The harness records requested masks only, by design.

## Results (median throughput across repeats; p50 pooled per arm)

| Arm | Config | Throughput (req/s) | p50 latency (µs) | Host overlap |
|---|---|---|---|---|
| 1 | 1 ctx @ core 0 | 942.7 | 1025 | — |
| 2 | 1 ctx @ core 1 | 948.2 | 1023 | — |
| 3 | 2 ctx @ cores 0+1 | 1069.1 | 1726 | 0.93 |
| 4 | 1 ctx @ mask 0_1 | 875.2 | 1111 | — |
| 5 | 2 ctx @ core 0 (control) | 1033.8 | 1738 | 0.88–0.94 |

Comparisons (ratio to arm 1): separate cores **1.13×**, same-core control
**1.10×**, dual-mask **0.93×**, core 1 vs core 0 **1.01×**. Per-repeat
throughputs of arms 3 (1067–1085 rps) and 5 (1031–1078 rps) overlap.

## Interpretation (hedged, per handoff discipline)

1. **The same-core control is statistically indistinguishable from the
   separate-cores arm** (per-repeat ranges overlap). If distinct cores
   executed concurrently, arm 3 should clearly outscale arm 5; it does not.
   The small (~10–13%) two-context gain with near-doubled per-request
   latency and ~93% host overlap is the signature of host-side pipelining
   over a serialized device/runtime path — two requests in flight, each
   taking ~2× as long.
2. **Cores are symmetric** for single-stream work (arm 1 ≡ arm 2).
3. **Dual-mask (0_1) costs ~8%** for this model vs. a single core.
4. Consistent hypotheses we cannot distinguish host-side: the runtime or
   driver serializes command submission; the Python GIL partially serializes
   call issue; or a ~1 ms, 70 KB-working-set model is simply too small to
   exercise two cores. Resolving this is G4 (device-side profiling/trace
   interfaces) and/or a larger workload — out of scope here. **Follow-up
   (#17):** with ResNet50 (~27 ms/call), separate cores do outscale the
   same-core control; see `docs/results-multicontext-resnet50.md`.
   **Follow-up (#18):** with one process per context, both two-context arms
   reach ~1.6–1.75× (threads: 1.10–1.13×) but still equal each other. The
   thread ceiling was the shared interpreter, and per-call host work, not
   NPU-core occupancy, limits this model; see
   `docs/results-process-parallelism.md`.
5. Near-1× scaling is a result about **this model, runtime, and host code
   path**, not a general claim that RK3576 NPU cores cannot run
   concurrently.

## Provenance

run.json carries git commit, host identity, resolved packages, model/input
hashes, arm order per repeat, seed, clock info, a coverage map (device core
execution, accepted mask, and GIL serialization explicitly NOT observed),
and the backend identity including the loaded librknnrt path + SHA256
(2.3.2, `d31fc19c…c738e8`) — the runtime claim above is backed by the
artifact, not just run logs. Requested core masks only (see G0). Validation
ran outside submit→complete windows and outside each throughput window.
Worker exceptions abort the experiment loudly rather than silently dropping
a context. Raw evidence in `results_multicontext/`, packaged via
`make evidence`.
