# STREAM co-run: memory contention between CPU and NPU — 2026-10-26 (issue #20)

Pre-registered in `docs/preregistration-stream-corun.md` (commit a2b69a7,
pushed before any measured run). The board ran unattended from 20:45:46Z to
21:01:12Z: 12 arm executions (6 arms × 2 seeded passes). Every execution
recorded `git_commit` a2b69a7 with a clean tracked tree and passed its
manipulation checks.

What is measured is **STREAM-reported CPU-side bandwidth + co-run
interaction**:
- **STREAM:** its own timing of its kernels.
- **RKNNLite:** `RKNNLite.inference` call wall time (not NPU execution time).
- **Vendor:** `rknn_run` times the vendor binary reports itself.

The NPU's own bandwidth demand is NOT measured. Energy and power are NOT
measured.

## Headline

**Contention exists in both directions, and it is reproducible to within
0.2% between passes.**

| Direction | Alone | Co-run | Ratio of medians (p1 / p2) |
|---|---|---|---|
| NPU (ResNet50) slows STREAM: Triad, average-time rate | 7.27–7.29 GB/s | 6.00–6.02 GB/s | **×0.826 / ×0.825** |
| STREAM slows the RKNNLite call (A53 submitter) | 33.66–33.75 ms | 36.66–36.96 ms | **×1.094 / ×1.092** |
| STREAM slows the vendor `rknn_run` | 23.42–23.56 ms | 24.95–24.97 ms | **×1.059 / ×1.061** |

Ranges are over both passes' three values per arm; within each pass the
alone and co-run ranges are disjoint.
- **STREAM** loses 17.5% of its Triad rate to one ResNet50 context.
- **The ResNet50 call** loses 9% to four STREAM threads.
- **The device-side `rknn_run`** loses 6%.

All four STREAM kernels lose 17–19% of their average-time rate and 11–15% of
their best rate.

## Predictions and checks

| | Rule (pre-registered) | Pass 1 | Pass 2 | Result |
|---|---|---|---|---|
| P1 | Every CS Triad avg-time rate < every S rate; median(CS)/median(S) ≤ 0.98 | 6.00–6.01 < 7.27–7.29 GB/s; ×0.826 | 6.00–6.02 < 7.28–7.28; ×0.825 | **PASS** |
| P2 | Every CN run median > every N run median; ratio ≥ 1.02 | 36.66–36.94 > 33.66–33.71 ms; ×1.094 | 36.66–36.96 > 33.71–33.75; ×1.092 | **PASS** |
| P3 | Every CV invocation median > every V; ratio ≥ 1.02 | 24.95–24.97 > 23.53–23.56 ms; ×1.059 | 24.95–24.97 > 23.42–23.52; ×1.061 | **PASS** |
| M1 | Overlap, placement, validity | all 6 arms | all 6 arms | **PASS** |
| M2 | DDR at 2736 and NPU at 950 MHz before ≥ 95% of N and CN calls | 100% / 100% | 100% / 100% | **PASS** |
| M3 | A72 at 2208 MHz for ≥ 95% of S and CS foregrounds | 1.000 / 0.997 | 1.000 / 0.997 | **PASS** |

**M1 detail:**
- **CN and CV:** background STREAM covered ≥ 99.99% of the measured
  foreground. Every probed background STREAM had its 4 threads bound one per
  core in CPUs 4–7.
- **CS:** the background `benchmark.py` started 8.05 s before the first STREAM
  invocation, outlived the last by 32.6–32.7 s, and exited 0.
- **Every arm:**
  - every NPU process was verified on CPUs 0–3;
  - every `benchmark.py` output was correct (max_abs_error 0.020383, as in
    #24);
  - the vendor binary mapped `/usr/lib/librknnrt.so`;
  - all 12 measured STREAM invocations validated, with their threads bound.

## Per-kernel STREAM rates (MB/s = 10⁶ B/s; three invocations per arm)

| Kernel | S avg-time rate (p1 / p2) | CS avg-time rate (p1 / p2) | avg ratio | best-rate ratio |
|---|---|---|---|---|
| Copy | 8574–8611 / 8573–8597 | 6937–6989 / 6949–6958 | ×0.810 / ×0.809 | ×0.858 / ×0.857 |
| Scale | 8716–8741 / 8731–8746 | 7193–7234 / 7211–7219 | ×0.828 / ×0.826 | ×0.885 / ×0.869 |
| Add | 7503–7509 / 7492–7507 | 6209–6218 / 6187–6211 | ×0.827 / ×0.825 | ×0.878 / ×0.859 |
| Triad | 7271–7289 / 7278–7285 | 6000–6010 / 6001–6016 | ×0.826 / ×0.825 | ×0.864 / ×0.867 |

- **Best vs average under co-run:** the best rate degrades less than the
  average, and its spread widens (Triad best 6.24–7.06 GB/s). Some iterations
  land while the NPU is between calls; this is why the average-time rate was
  registered as primary.
- **The background STREAM in CN** completed one invocation per pass under the
  RKNNLite load: Triad 6.20 GB/s (descriptive; the foreground included the
  NPU process's model load).

## Context

- **DDR level:**
  - **STREAM arms:** DDR (`dmc`) stayed at 2736 MHz for ≥ 99.2% of every
    STREAM-alone foreground and 100% of every co-run foreground.
  - **RKNNLite-alone:** every call started at 2736 MHz (M2). The arm's
    foreground spent ~11% of its interval at 1320 MHz, during model load.
  - **Vendor-alone:** per-loop DDR is not recorded; its foreground spent ~11%
    at 1320 MHz, the binary's model loads. Its invocation medians were stable
    to ±0.07 ms.
  - **Asymmetry:** STREAM can only have *raised* DDR for the co-run NPU arms,
    so DVFS cannot have created the NPU-side slowdown.
- **CPU:** in S and CS, STREAM's A72 cores ran at 2208 MHz throughout (M3).
- **Thermal (sensor readings, not a controlled state):**
  - **bigcore:** rose from 51–60 °C to 62–74 °C over each STREAM-bearing arm,
    with no sign of throttling (M3).
  - **ddr:** followed it (49–58 → 62–73 °C).
  - **Settle:** the 30 s settle let it fall back to 54–60 °C.
- **Background NPU in CS:** RKNNLite median 37.12 / 37.16 ms, ×1.10 its alone
  level, consistent with P2.

## Interpretation

1. **The contention is real and large on the CPU side.** One ResNet50 context
   on the NPU costs four STREAM threads 17–19% of their sustained bandwidth.
   - **What it does not tell us:** how many bytes the NPU moves. STREAM's
     loss is ~1.27 GB/s of Triad rate. At ~27 calls/s, #17's estimate of
     ~50 MB of fp16 weights per inference would be ~1.35 GB/s of weight
     reads. That agreement is arithmetic, **not a measurement** of the NPU's
     demand.
   - **Where it sits:** the DRAM controller, the interconnect or a shared cache;
     not separated.
2. **The NPU side loses less, and more of its loss is host-side.**
   - **Increments:** the RKNNLite call grows by ~3.1 ms (×1.09); the vendor
     `rknn_run` grows by ~1.4 ms (×1.06).
   - **Derived, not measured:** assume the device part of the call slows alike
     in both engines (same model, same requested core). Then roughly half of
     the RKNNLite slowdown (~1.7 ms) falls outside `rknn_run`: the A53-side
     re-layout and transfer #24 sized at ~11 ms, which is memory-bound too.
   - This is the opposite of the alternative the pre-registration named (a
     larger `rknn_run` ratio would have pointed at the device side).
3. **The registered ratios are stable.**
   - **Between passes:** the three registered ratios (Triad average-time
     rate, RKNNLite call, vendor `rknn_run`) differ by ≤ 0.002. The other
     kernels' average-time ratios differ by ≤ 0.003, and the best-rate ratios
     by up to 0.016.
   - **Within an arm:** spreads are ≤ 0.3% for the STREAM Triad rates, ≤ 0.2%
     for the NPU-alone medians, and ≤ 0.8% for the co-run NPU medians.
   - **Scope:** these effect sizes hold for this placement (STREAM on 4 A72
     cores, NPU submitter on the A53 cluster), this STREAM size and thread
     count, and one ResNet50 context. Other configurations are not measured.

## Deviations and disclosures

- **Before the pre-registration** (both smokes disclosed in it, not data):
  - **Smoke 1** showed the arm-level residency interval spanning the CS lead
    and tail, so M3 was re-scoped to a foreground-bracketed residency pair. It
    also showed one STREAM invocation taking ~20 s, so the CS background grew
    to 2800 calls.
  - **Smoke 2** confirmed both changes.
  - The smokes' ratios (×0.82–0.825, ×1.085–1.090, ×1.089–1.106) were seen
    before the thresholds were committed. The thresholds (0.98 / 1.02) were
    drafted before any STREAM ran on the board and were not changed.
- **Vendor ratio:** the vendor smoke ratio (×1.089–1.106) was higher than the
  measured ×1.06. The smokes used 50 loops per invocation against the
  registered 200.
- **Keeper and audio:** one keeper ssh session spanned the run. The user audio
  units were stopped before the start and restored after it; the greeter's
  PipeWire pair kept running. Nobody connected between 20:45:46Z and the
  status check at 21:04:58Z.
- **No arm failed; nothing was re-run.**

## Coverage — NOT measured

- **NPU bandwidth demand (bytes/s): NOT measured.** Only the interaction is.
  The coverage entry is "STREAM-reported CPU-side bandwidth + co-run
  interaction".
- **NPU execution time on the device: NOT measured.** `inference_us` is call
  wall time; `rknn_run` is the vendor binary's self-report.
- Per-loop DDR level in the vendor arms: not recorded (residency only).
- Where the contention sits (DRAM, interconnect, cache): not separated.
- Energy and power: NOT measured. Thermal: sensor readings only, not
  controlled.
- Other thread counts, array sizes, placements, NPU loads (two contexts, other
  models): not measured.

## Provenance

- **Code:** branch `feature/stream-corun` at a2b69a7 on the board (git
  bundle), tracked tree clean for every arm.
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`, the same boot as #24 (2026-10-26 19:41:43).
  Governors uncontrolled (`ondemand`, `dmc_ondemand`, `rknpu_ondemand`).
- **STREAM:** `stream.c` 5.10, SHA256 `a52bae5e…692b`, unmodified.
  - Built by `make stream-build` in `debian@sha256:854dd8ab…ef9f61` (gcc
    12.2.0), `-O2 -fopenmp -DSTREAM_ARRAY_SIZE=20000000 -DNTIMES=100`.
  - Binary `979f39a2…4b48` (two builds byte-identical); runtime libgomp1
    12.2.0-14+deb12u1.
  - 4 threads, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`, CPUs 4–7 (verified
    per thread).
- **NPU:**
  - **Model and runtime:** `artifacts/resnet50_rk3576.rknn` `0f754bf5…df120`
    (input `e912d821…a394c`, reference `d1ea19f0…c405e`, atol 0.06, rtol 0).
    librknnrt 2.3.2 `/usr/lib/librknnrt.so` `d31fc19c…738e8`; core mask 0
    requested.
  - **Vendor binary:** `rknn_benchmark` v2.3.2, `abdf4ced…f2da`, checked
    against its provenance before each vendor arm.
- **Evidence:** gitignored, pulled to the host.
  - `results_board_stream_corun_runs/`: per arm, `arm.json` with:
    - process lifetimes, STREAM outputs and thread placement;
    - vendor per-loop rows;
    - residency deltas for the arm and its foreground;
    - thermal readings, binary identities, git state and coverage.

    Plus `benchmark.py` output directories, logs and `schedule.txt`.
  - `results_board_stream_corun/`: progress log, audio-daemon snapshots, both
    smokes, and `report.json`.
- **Analysis:** `python3 scripts/stream_corun.py --mode analyze` (stdlib)
  reproduces `report.json` on the host.
