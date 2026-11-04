# RKNNLite `async_mode` is a no-op — 2026-11-04 (issue #21)

A semantics probe, not a measurement and not a registered experiment. It
answers one question: what does `RKNNLite.init_runtime(async_mode=True)` do on
this board's runtime? It is the evidence for the RKNN "Submission:
non-blocking" row in `docs/design-engine-interface.md`.

**Labels.** Every time here is a host call boundary (`time.perf_counter_ns`,
CLOCK_MONOTONIC) and is shown with its n. None is NPU execution time, and no
device event is implied. One probe per model is not a measurement, so no
async-vs-sync timing difference is claimed.

## Headline

**`async_mode=True` has no observable effect.**
- The toolkit passes `RKNN_FLAG_ASYNC_MASK` to `rknn_init`, but always calls
  `rknn_run` blocking (`non_block=0`), and RKNNLite exposes no way to change
  that.
- Every call returns its own input's output, bit-identical to a sync context
  (lag 0).
- Frame ids are always 0.
- The wait stays inside `run()`.

So no non-blocking handoff exists to map onto the frozen engine boundaries.
RKNN contexts keep submitting blocking only, and `--nonblocking` stays refused
for RKNN. There is no finding against the frozen schema.

## Method

`scripts/rknn_async_probe.py` (#93; attribution and frame-id parsing fixed in
#94; schema `rknn-async-probe-0.2`):
- K distinct inputs, plus a separate flush input. Input 0 is the harness
  input; the others are seeded normal draws (seed 21).
- An independent sync context gives each input's reference output.
- Each output is attributed to the input whose reference it equals
  **bit-exactly**. The harness tolerance (2e-3 / 0.05) cannot separate the
  small CNN's ±0.03 outputs: 173 of 528 reference pairs fall inside it. The
  exact references were all distinct: 33/33 (CNN) and 17/17 (ResNet50).
- Passes, each in a fresh context:
  - sync, and sync + `get_frame_id`;
  - async + `get_frame_id`, back-to-back;
  - async + `get_frame_id`, with a 20 ms gap between calls (does a lag depend on timing?);
  - async without frame ids;
  - async + core mask 0, and sync + core mask 0.
- `run()` and `get_outputs()` inside the vendor wrapper's `inference()` are
  timed separately.

Models:
- `small_cnn_rk3576.rknn`, K=32;
- `resnet50_rk3576.rknn`, K=16. Its ~27 ms call makes "which call blocks?"
  easy to resolve.

The first run, at `1d6bc06`, was discarded as tool-defective: tolerance
attribution, and a mis-parsed frame-id list. #94 fixed both. Exact
re-attribution of that run's stored values agreed with everything below.

## Observations

| Item | Small CNN | ResNet50 |
|---|---|---|
| First call (all 5 async passes) | its own input's output, bit-identical to sync; ids `[0, 0]` | same |
| Lag, every async pass | 0 on 32/32 calls | 0 on 16/16 calls |
| Frame ids (`get_frame_id=True`) | `[outputs…, get_outputs id, run id]`, always `[0, 0]`, sync and async | same |
| Extra calls to retrieve the last frame | 0 | 0 |
| Core mask 0 with `async_mode=True` | `init_runtime` returns 0; same semantics | same |

Per-call wall time, descriptive: medians over calls 1..K−1.

| Pass | small CNN wall (n=31) | ResNet50 wall (n=15) | ResNet50 `run()` | ResNet50 `get_outputs()` |
|---|---|---|---|---|
| sync | 1133 µs | 27.0 ms | 20.7 ms | 0.27 ms |
| sync + frame id | 1113 µs | 27.1 ms | 20.7 ms | 0.25 ms |
| async + frame id | 1128 µs | 33.4 ms | 27.4 ms | 0.30 ms |
| async, 20 ms gap | 1203 µs | 33.7 ms | 27.5 ms | 0.30 ms |
| async, no frame id | 1137 µs | 27.1 ms | 20.7 ms | 0.26 ms |
| async + core mask 0 | 1122 µs | 27.0 ms | 20.7 ms | 0.27 ms |
| sync + core mask 0 | 1140 µs | 33.1 ms | 27.4 ms | 0.30 ms |

- **Where the wait is:** in both modes it sits inside `run()`. Async mode does
  not move it into `get_outputs()`.
- **ResNet50's two levels are not about the mode:** the 27 vs 33 ms levels do
  not follow it (one sync pass is at 33 ms, two async passes at 27 ms). They
  look like #24's CPU-cluster bimodality, since the probe does not pin CPUs.
  That is consistent, not shown.

## Mechanism

Shown with gdb breakpoints on `librknnrt.so` (`rknn_init`'s `flag`;
`rknn_run`'s `rknn_run_extend`), running the same two-call script in each mode:

| | `rknn_init` flag | `rknn_run` extend | output |
|---|---|---|---|
| `async_mode=False` | `0x1` (PRIOR_MEDIUM) | `non_block=0`, `timeout_ms=0` | own frame |
| `async_mode=True` | `0x5` (PRIOR_MEDIUM \| `RKNN_FLAG_ASYNC_MASK`) | `non_block=0`, `timeout_ms=0` | own frame |

`rknn_api.h` says the async flag makes `rknn_outputs_get` "directly retrieve
the result of the previous frame". Under a blocking `rknn_run`, the latest
completed frame is the current one, so the flag changes nothing that can be
observed. The runtime's debug logs (`RKNN_LOG_LEVEL=5`) for the two modes
differ only in per-op timings and the DDR frequency it read.

## Consequence for the engine

- Non-blocking submission (#48) needs a handoff that returns before
  completion, with completion observed separately. RKNNLite's `inference()`
  has none in either mode.
- A "lagged pipeline" mapping (completion observed at the next call's return,
  `inflight_per_context` = depth) does not apply: the depth is 0.
- The capability row is therefore **rejected**, and the frozen `clocks` block
  is unchanged.
- Real non-blocking RKNN submission would need the C API (`rknn_run` with
  `non_block=1`, then `rknn_wait`/`rknn_outputs_get`) through another backend.
  That would be a new issue.

## Coverage

| Quantity | Status |
|---|---|
| Output pairing, lag, frame ids, flush | observed: 2 models, 5 async passes each |
| Async flag passed to librknnrt; `rknn_run` blocking flag | observed (gdb) |
| Which wrapper call blocks | observed (`run()` vs `get_outputs()` host boundaries) |
| Async-vs-sync latency or throughput difference | **NOT measured** (one unpinned probe; descriptive only) |
| NPU execution time, device events | **NOT measured** (RKNNLite exposes none) |
| C API `non_block=1` + `rknn_wait` semantics | **NOT measured** (unreachable from RKNNLite) |
| Multi-threaded or multi-context async | **NOT measured** |
| Models other than the small CNN and ResNet50 | **NOT measured** |

**Limitation.** The probe's `stored_reference_match` applies the small-CNN
default tolerance to every model, so it reads False for ResNet50. At ResNet50's
own justified tolerance (atol 0.06), input 0 passes: max |Δ| 0.020, top-1
equal.

## Provenance

| | |
|---|---|
| Board | Radxa ROCK 4D (RK3576), governors at boot `ondemand`, idle apart from `rknn_server` |
| Commit | `7c66f9f`, clean (both probe runs) |
| Runtime | rknn-toolkit-lite2 2.3.2; mapped `/usr/lib/librknnrt.so` sha256 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8` |
| Small CNN | model `327a5216c9e09db092aec96dd0e8b13ad8964de0ffba29651a8a218cfe7489d3`, input `16f2642936966d84cf681beb46f089cfa15552bad1628fdc424a7b9892357c44`, reference `d1543895d7ba12387536a8de1f276691e15ef6cc484d7bc76cddfb27c673ec7d` |
| ResNet50 | model `0f754bf5fd0e6146c0a2c9a74e35dd5a9d2ec1d64cc23bc700ad90d51b6df120`, input `e912d821e6d8c0f11b968f91c443a28cd2164856aae7722551bba5a0f86a394c`, reference `d1ea19f0c757a0d8f275942775493e15e6816e4ce1fbd3457c00e8c9ab3c405e` |
| Host tests | `rkbase:latest` sha256:4905c586…, `make test` 664 OK |
| Raw output | board `results_rknn_async_probe/{small_cnn,resnet50}.json` (gitignored) |
| Issue comment | #21, 2026-11-04 |
