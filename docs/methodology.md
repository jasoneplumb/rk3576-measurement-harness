# Measurement methodology and uncertainty

## What is measured

Each iteration times three stages with `time.perf_counter_ns` (monotonic,
high-resolution; clock info is recorded in every summary):

| Stage | Boundary | Meaning |
|---|---|---|
| `preprocess_us` | contiguous float32 copy of the stored input | host memory-copy cost only |
| `inference_us` | synchronous runtime call (`session.run` / `RKNNLite.inference`) | **call wall time**, including Python binding, scheduling, and driver overhead |
| `postprocess_us` | flatten + argmax | host postprocessing cost |
| `total_us` | sum boundary t0→t3 | end-to-end per-call wall time |

Correctness comparison against the stored reference happens **outside** the
timed region. Trace/span IDs are generated outside timed intervals.

## Protocol

- 30 warm-up iterations (discarded), 200 measured iterations, 3 runs per
  invocation; plus one independent repeat invocation (`make bench-repeat`),
  giving six run medians across two processes.
- Single-threaded ONNX Runtime (`intra_op=inter_op=1`), CPUExecutionProvider.
- Summary statistics per run: median, p95, min, max, mean, sample stddev;
  cross-run spread reported as `run_median_range_us`.

## Directly measured vs. not

- **Directly measured:** stage wall times above; output correctness vs. reference.
- **Derived:** summary percentiles, cross-run median range.
- **Unobserved:** NPU execution time, memory bandwidth, power, thermal state —
  all explicitly marked `NOT measured` in the summary `coverage` map.
- **Unsupported:** cross-device confidence intervals; hardware counters.

## Known uncertainty sources

1. **Virtualization:** host runs execute in Docker Desktop on macOS — an x86-64
   Linux VM. Hypervisor scheduling adds jitter and the numbers characterize the
   VM, not bare metal and not the RK3576.
2. **Timer overhead:** at ~tens of microseconds per stage, call overhead and
   timer resolution are non-negligible; short stages are overhead-dominated.
3. **Uncontrolled environment:** host background load, CPU frequency scaling,
   and thermal state are not controlled or recorded.
4. **Python dispatch:** every boundary includes interpreter overhead.
5. No clock calibration or confidence intervals are claimed.

## Claims discipline

- `inference_us` is synchronous API call wall time. It is never reported as
  accelerator execution time.
- Host (ORT/CPU) numbers say nothing about RK3576 NPU latency.
- RKNN conversion or simulator success is not evidence of NPU execution.
