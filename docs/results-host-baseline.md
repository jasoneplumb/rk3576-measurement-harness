# Host baseline results — 2026-10-17

Host CPU baseline inside the pinned container. **These numbers characterize
ONNX Runtime CPU calls in a Docker Desktop Linux VM on an Intel Mac. They say
nothing about RK3576 NPU latency.** See `docs/methodology.md`.

## Provenance

- Git commit: `6d8b30d` (clean tree)
- Container: `rkbase:latest` (Ubuntu 22.04, linux/amd64), Docker Desktop VM
  kernel `6.12.76-linuxkit`
- onnxruntime 1.19.2 (CPUExecutionProvider, 1 intra/inter-op thread),
  numpy 1.26.4, Python 3.10, onnx 1.16.2
- Model `small_cnn.onnx` SHA256 `2ee37148…e2511fe`; input `16f26429…357c44`;
  reference `d1543895…73ec7d` (hashes stable across regenerations)
- Protocol: 30 warm-up + 200 measured iterations × 3 runs × 2 independent
  invocations = 1200 measured samples (raw JSONL retained locally in
  `results*/`, not committed)

## Correctness (G3)

All 1200 samples matched the stored reference within atol=1e-5 / rtol=1e-5
(`all_correct: true` in both invocations).

## Inference-call wall time (synchronous `session.run`, not accelerator time)

| Invocation | Run | median (µs) | p95 (µs) |
|---|---|---|---|
| results | 0 | 63.6 | 139.7 |
| results | 1 | 60.9 | 121.9 |
| results | 2 | 60.1 | 122.8 |
| results_repeat | 0 | 60.4 | 109.5 |
| results_repeat | 1 | 60.2 | 121.8 |
| results_repeat | 2 | 60.2 | 114.4 |

Cross-run median spread: 3.5 µs within invocation 1 (first run slightly
elevated — residual warm-up/cache effects), 0.2 µs within invocation 2.
Overall run-median spread across all six runs: ≈3.5 µs (~6 % of the median).

Stage medians (typical run): preprocess ≈3.0 µs, inference ≈60 µs,
postprocess ≈6.4 µs, total ≈70 µs.

## Uncertainty

p95 is ~2× the median and per-run stddev is large relative to the median
(~32 µs on run 0): at the ~60 µs scale, VM scheduling jitter and Python/timer
overhead dominate the tails. Medians are the stable statistic here. No
confidence intervals are claimed; environment (host load, frequency scaling,
thermal) was uncontrolled. NPU execution, memory bandwidth, power, and thermal
are explicitly NOT measured.

## Gate status at time of writing

G1 ✅ build · G2 ✅ model+validation (deterministic hashes) · G3 ✅ correctness ·
G4 ✅ 6 runs raw evidence · G5 ✅ provenance/coverage/uncertainty ·
G6 ✅ repo with committed sources (private when recorded) · G7 see `docs/results-rknn-conversion.md` (optional)
