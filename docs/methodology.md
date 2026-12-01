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

**Placement (optional, summary schema 1.3).**
- **`--cpus`:** sets the process's CPU affinity before the backend loads, and
  verifies it against `/proc/self/status` `Cpus_allowed_list`. Every summary
  records requested and verified affinity, plus a cpufreq snapshot before and
  after.
- **`--record-placement`:** adds per-call fields, read just before and just
  after each timed call, never inside it:
  - the calling thread's CPU (`/proc/thread-self/stat` field 39);
  - that CPU's policy frequency;
  - the DDR and NPU devfreq.

  No governor is set; frequencies are observed. On this board the submitting
  thread's cluster sets ResNet50's call time (A72 ~26 ms, A53 ~34 ms;
  `docs/results-resnet50-bimodality.md`), so placement belongs in the
  provenance of any CPU-sensitive call time.

## Protocol

- 30 warm-up iterations (discarded), 200 measured iterations, 3 runs per
  invocation; plus one independent repeat invocation (`make bench-repeat`),
  giving six run medians across two processes.
- Single-threaded ONNX Runtime (`intra_op=inter_op=1`), CPUExecutionProvider.
- Summary statistics per run: median, p90, p95, p99, min, max, mean, sample
  stddev; cross-run spread reported as `run_median_range_us`. Percentiles use
  linear interpolation (NumPy's default) and are recomputed independently by
  `scripts/recompute_summary.py` (stdlib only).
- **p90 and sample size (#99).** p90 is reported for comparison with the MLPerf
  Inference SingleStream convention (90th-percentile latency). At the
  200-iteration default, p99 rests on a run's top two or three samples.
  `make bench-1024` runs 1,024 iterations per run, the early MLPerf SingleStream
  minimum query count; current MLPerf rules are version-dependent and were not
  checked. Each summary states its basis in `percentile_basis`
  (`samples_per_run`, `reaches_reference_sample_size`). **This harness is not
  MLPerf LoadGen, and no run is an MLPerf result.**
- **Memory footprint (#100, schema 1.5).** `memory_footprint` records the
  process peak resident set (`/proc/self/status` VmHWM, with `ru_maxrss` as a
  cross-check) and the model file size. It is read once, after the measured
  loop. It is process-level: it includes the interpreter, NumPy, the runtime and
  model load. Buffers the RKNN driver allocates outside the process (DMA heap /
  CMA) are **NOT measured**: RKNNLite 2.3.2 has no context-memory query and the
  board kernel's `rknpu` debugfs has no `mm` node (checked 2026-11-07).
  `benchmark.py`, `stream_eval.py` and `live_eval.py` record it.
- Summary schema 1.4 (#99) adds `p90_us`/`p99_us` per stage and
  `percentile_basis`. Summaries written before 1.4 lack them and still verify;
  a 1.4 summary must carry them.

## Directly measured vs. not

- **Directly measured:** stage wall times above; output correctness vs. reference.
- **Derived:** summary percentiles, cross-run median range.
- **Unobserved:** NPU execution time, power, thermal state — all explicitly
  marked `NOT measured` in the summary `coverage` map.
- **Memory bandwidth:** a plain benchmark run still records it as
  `NOT measured`. The STREAM co-run experiment (`docs/results-stream-corun.md`)
  measures **STREAM-reported CPU-side bandwidth + co-run interaction**: the
  degradation of an unmodified STREAM run on the A72 cluster and of the NPU
  workload when they share the memory system. The NPU's own bandwidth demand
  stays NOT measured.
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

## Independent verification

- **Correctness oracle** (`make oracle`): the forward pass is recomputed
  directly in NumPy from the weights stored in the ONNX file, with no ONNX
  Runtime involved. Two independent implementations must agree within 1e-5.
- **Statistics recomputation** (`make verify`): every published summary
  statistic is recomputed from the raw JSONL samples by a stdlib-only script
  (no NumPy) and compared; any divergence fails. Runs on the host interpreter,
  outside the container that produced the numbers.
- **Evidence bundle** (`make evidence`): raw samples, summaries, manifests,
  tolerance justification, and conversion logs are packaged into a tar.gz with
  an internal SHA256SUMS manifest and an external bundle checksum. Packaging
  refuses evidence that fails recomputation.

## FP16 tolerance basis (RKNN path)

RKNN conversion lowered tensors to float16 even unquantized. The oracle also
runs an FP16 emulation (inputs, weights, and inter-op activations rounded to
float16, float32 accumulation) and writes
`artifacts/tolerance_justification.json`. The default rknn tolerance
(atol=2e-3, rtol=0.05) must satisfy two conditions: at least 4× the emulated
fp16 deviation (measured: ~430×), and no more than 25% of the peak output
magnitude (measured: ~6%) so it can still discriminate wrong outputs. The
emulation is an empirical scale, **not a bound** — the NPU's accumulation
order and internals differ (the compiler also rewrote GlobalAveragePool into
Convs), so board outputs may exceed the tolerance; that outcome is a finding
to investigate, not noise to be absorbed by silently widening tolerances.

Workloads whose correctness cannot rest on the NumPy oracle (ResNet50, the
MLPerf Tiny DS-CNN) carry their own justification, produced before any board
call by `scripts/simulator_tolerance.py`. `benchmark.py --tolerance-basis`
embeds that file in the summary and refuses an rknn run whose enforced
atol/rtol differ from the ones it justifies. `justify()` takes an optional
analytic floor on the scale. The KWS Stage 1 logits contract passes the fp16
output tensor's own rounding floor (`scripts/fp16_output_stage.py`), so a
lucky simulator cannot set a tolerance tighter than the output format can
represent. Saturated softmax outputs are compared at the logits level, with
the softmax evaluated host-side (`docs/results-kws-stage1.md`). KWS Stage 2
applies the same derivation per clip over a fixed 1000-clip corpus. It reports
accuracy as k/n with a Wilson 95% interval. A host/board difference is claimed
only from an exact McNemar test on the paired clips, never from a gap between
two point estimates (`docs/results-kws-stage2.md`). KWS Stage 3 adds a
feature-equivalence contract (F) for an on-board NumPy MFCC front end. Its
tolerance scale is the reference pipeline's own float32 error, max |TF
float32 − TF float64|, taken on clips held out from the evaluated subset,
with the same 4× margin. A discrimination check shows that the tolerance
rejects plausible wrong implementations. Its timed pipeline records the
process's CPU affinity, because placement on the A53 or A72 cluster changes
every stage (`docs/results-kws-stage3.md`). KWS Stage 4 runs the
pipeline as a stream. Detection latency there lives in one timestamp domain,
the stream's sample clock: event onset is a sample index, and the decision
time is the end sample of the deciding window. Per-window wall times are
recorded alongside in their own namespace, and are reported only as
throughput against the real-time rate, never as latency. Detection
parameters are tuned on a disjoint development stream and frozen before the
evaluation stream runs. Misses are reported as k/n with a Wilson interval,
and false activations as a count with the stream length and an exact Poisson
rate per hour (`docs/results-kws-stage4.md`). KWS Stage 4b adds live
acquisition, and with it a second clock. The capture sample clock
(edge-audio's `first_sample_index`, advanced across announced loss) carries
window ends and decisions. `CLOCK_MONOTONIC` carries acquisition and
decision instants. The two are joined only by one anchor per 20 ms block:
the instant the capture process held it, plus the ALSA driver's
(position, timestamp) pair.
- **Acquisition-to-decision latency** is defined entirely on
  `CLOCK_MONOTONIC`, per window. It is reported per observed CPU
  frequency, because the uncontrolled `ondemand` governor sets its mode.
- **Capture loss** is counted from the hardware pointer and the bounded
  queue, never inferred from time. Every gap must equal the loss its events
  announce.
- **A digitally injected reference** must reproduce the file-fed stage bit
  for bit before live results are compared with it
  (`docs/results-kws-stage4b.md`).

## Output validation

Every sample's output is checked outside the timed region for element count,
finiteness (NaN/Inf fail regardless of tolerance), and tolerance against the
stored reference; each run additionally records output shape and dtype from
one untimed probe call. A malformed output is a recorded failure, never a
crash and never a silent pass.

## Claims discipline

- `inference_us` is synchronous API call wall time. It is never reported as
  accelerator execution time.
- Host (ORT/CPU) numbers say nothing about RK3576 NPU latency.
- RKNN conversion or simulator success is not evidence of NPU execution.

## Dependency pins and known advisories

The toolchain is pinned exactly (`requirements.txt`, `requirements-kws.txt`)
because a version change can change generated model bytes. The determinism
gate regenerates the model and diffs `artifacts/model_manifest.json` against
the first run, and every stored reference and tolerance is keyed to the
toolchain that produced it. A pin moves only with its references
regenerated and the toolchain change recorded against results already
published.

That has a cost, stated here rather than left for a reader to find:
**29 open Dependabot advisories stand against these pins** (issue #123).
Two distinct `protobuf` advisories apply, and they do not share a fix:

| Advisory | Fixed in | `requirements.txt` (4.25.8) | `requirements-kws.txt` (3.20.3) |
| --- | --- | --- | --- |
| GHSA-8qvm-5x2c-j2w7 | 4.25.8 | cleared | open — `tf2onnx` caps `protobuf<4` |
| GHSA-7gcm-g887-7qv7 | 5.29.6 only | open — `opentelemetry-proto` caps `protobuf<5.0` | open |

With 13 `onnx` advisories against each file, that is 14 + 15 = 29.

**Why they are not an exposure here.** The high-severity `onnx` advisories
are untrusted-model threats: path traversal, path traversal via symlink,
TOCTOU arbitrary file read/write in `save_external_data`, a malicious model
crashing the loader, and `onnx.hub.load(silent=True)` suppressing repository
warnings. This harness parses only two kinds of model: ones it generates
itself, and zoo models whose SHA-256 is pinned in the preparing script and
enforced before anything parses the file (`scripts/prepare_resnet50.py`,
`scripts/prepare_mobilenetv2.py`, which exit non-zero on a mismatch). It
never calls `onnx.hub.load`. A reader who wants to check that claim should
look at those hash gates, not at the version numbers.

**What is held, and why.**

- `onnx==1.16.2` — clearing every advisory needs 1.22.0, six minor versions
  of model-generation behaviour away. Moving it invalidates the stored
  references for every published result.
- `protobuf==3.20.3` in `requirements-kws.txt` — held by `tf2onnx==1.16.1`,
  which requires `protobuf~=3.20`. `tf2onnx` 1.17.0 drops that ceiling, but
  changing it changes the KWS ONNX export and so the Stage 0–6 references.
- `protobuf==4.25.8` in `requirements.txt` — moved from 4.25.4, a patch
  inside the same minor, clearing GHSA-8qvm-5x2c-j2w7 at no reproducibility
  cost. It cannot go further: GHSA-7gcm-g887-7qv7 is fixed only in 5.29.6,
  and `opentelemetry-proto==1.27.0` requires `protobuf<5.0`. Reaching it
  means moving `opentelemetry-proto` to 1.28.0 or later, which requires
  `protobuf>=5.0` and changes the OTLP encoding `scripts/otel_export.py`
  builds its messages from — a coupled upgrade with its own verification,
  not a pin bump.

The distinction is the point: a pin is held when moving it would cost a
published result its provenance, not because updating is inconvenient.
