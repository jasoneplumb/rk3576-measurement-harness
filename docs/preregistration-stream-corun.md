# Pre-registration: STREAM co-run, memory contention between CPU and NPU (issue #20)

Committed and pushed before any measured run. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed run is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, committed addendum.

## Question and scope

Does a memory-bound CPU workload slow the NPU's ResNet50, and does the NPU
workload slow the CPU's memory traffic? This turns the coverage map's
`memory_bandwidth: NOT measured` into a measured **interaction**:
- **CPU side:** STREAM, alone and co-running with ResNet50 on the NPU.
- **NPU side:** ResNet50, alone and co-running with STREAM.

Degradation in each direction is reported, across repeats.

**Claims discipline:**
- **What degradation shows:** contention exists, and its size for *these*
  workloads.
- **What it does not show:** the NPU's absolute bandwidth demand.
- **Label:** the measured quantity is "STREAM-reported CPU-side bandwidth +
  co-run interaction", and nothing broader.
- **Where the contention sits:** it may be in the DRAM controller, the
  interconnect or a shared cache. These are not separated.
- **Call time:** `inference_us` is synchronous `RKNNLite.inference` call wall
  time, never NPU execution time.
- **Vendor timing:** `rknn_run` times are the vendor binary's own
  `gettimeofday` figures, in their own namespace.
- **Not measured:** energy, power and thermal *state*. Thermal-zone readings
  before and after each arm are recorded as descriptive sensor values.

**STREAM labelling.** STREAM's licence (clause 3b) requires results from runs
outside its Run Rules to be labelled, and a co-run is outside them. Every
STREAM figure here is a "STREAM-reported" rate from the unmodified 5.10 source.
None is a "STREAM benchmark result" in the Run Rules sense.

## Device under test (fixed for all runs)

- **Board:** as #24. Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`. One boot (2026-10-26 19:41:43 by `uptime -s`), the
  same boot as #24's run.
- **Audio daemons:** the user audio units are stopped for the whole run
  (`scripts/kws_stage6_board.sh audio-stop`), held by one keeper ssh session,
  and restored afterwards. The greeter's PipeWire pair keeps running.
- **Governors:** CPU `ondemand`, DDR `dmc_ondemand`, NPU `rknpu_ondemand`, all
  uncontrolled (no sudo) and recorded.
  - Per call, `benchmark.py --record-placement` reads CPU, DDR and NPU
    frequency.
  - Per arm and per measured foreground, `scripts/residency.py` deltas cover
    cpufreq, devfreq and NPU runtime PM.

## Software (fixed)

- **Code:** the runs execute at the commit that adds this file, on the board's
  checkout synced by git bundle (tracked tree clean). Every arm records
  `git_commit` and `git_dirty`.
- **STREAM:** `stream.c` revision 5.10 from cs.virginia.edu, SHA256
  `a52bae5e…692b`, unmodified.
  - Built by `make stream-build` (`scripts/build_stream.sh`) in the pinned
    arm64 bookworm container (`debian@sha256:854dd8ab…ef9f61`): gcc 12.2.0,
    `-O2 -fopenmp -DSTREAM_ARRAY_SIZE=20000000 -DNTIMES=100`.
  - Binary SHA256 `979f39a2…4b48`, checked against its build provenance before
    every arm. Two builds were byte-identical.
  - Arrays: 3 × 160 MB = 480 MB, ≫ the 1.5 MB of L2.
  - At run time it uses the board's `libgomp1` 12.2.0-14+deb12u1.
- **STREAM threads:** 4 (`OMP_NUM_THREADS=4`, `OMP_PROC_BIND=close`,
  `OMP_PLACES=cores`), with process affinity CPUs 4–7 set before exec.
  - Verified while each invocation runs: every thread's `Cpus_allowed_list` is
    one distinct core in 4–7.
- **NPU workload A: `benchmark.py` ResNet50 (RKNNLite).**
  - As #24: model SHA256 `0f754bf5…df120`, input `e912d821…a394c`, reference
    `d1ea19f0…c405e`, atol 0.06 / rtol 0, core mask 0 requested,
    `--record-placement`.
  - The submitter is pinned to the A53 cluster (CPUs 0–3), verified.
- **NPU workload B: vendor `rknn_benchmark`.**
  - The unmodified v2.3.2 binary (#18; SHA256 `abdf4ced…f2da`, checked against
    its provenance).
  - Same model, zero input set once, `rknn_run` only, core mask 0.
  - `LD_LIBRARY_PATH=/usr/lib`. The mapped library must be
    `/usr/lib/librknnrt.so` (2.3.2, `d31fc19c…738e8`).
  - CPU affinity 0–3 is set before exec and verified.
- **Placement (from #24):**
  - The NPU submitter runs on the A53 cluster. #24 found its call unimodal
    there (33.7 ms), while an unpinned submitter goes wherever EAS puts it.
  - With STREAM filling all four A72 cores, an unpinned or A72 submitter
    would share CPU time with STREAM, or be moved, and either would look
    like memory contention.
  - The driver itself runs on CPUs 0–3.

## Arms

| Arm | Measured foreground | Background (covers the foreground) |
|---|---|---|
| S | STREAM, 3 invocations back to back | — |
| N | `benchmark.py`, 30 warm-up + 200 × 3 runs | — |
| V | vendor, 3 invocations × 200 loops (5 warm-up each, fixed in the binary) | — |
| CS | STREAM, 3 invocations | `benchmark.py`, 30 warm-up + 2800 calls × 1, started 8 s before the first STREAM |
| CN | `benchmark.py`, 30 warm-up + 200 × 3 | STREAM back to back, started 3 s earlier; the invocation still running at the end is terminated |
| CV | vendor, 3 × 200 loops | STREAM back to back, as CN |

**Schedule.**
- **Order:** two passes, with the arms shuffled per pass by
  `random.Random(20 * 10 + pass)`. The second pass is the independent repeat.
  - Pass 1: CN, N, CV, CS, V, S
  - Pass 2: N, V, S, CN, CV, CS
- **Settle:** 30 s before each arm.
- **Execution:** unattended (`scripts/stream_corun_board.sh run-all`). Nobody
  connects to the board between the start and the computed end time.

## Measurands

- **STREAM:** per invocation, per kernel (Copy, Scale, Add, Triad):
  - the best rate (from the minimum time);
  - the average-time rate: bytes / average time, MB/s = 10⁶ B/s.

  The **average-time Triad rate** is the primary STREAM measurand. The best
  time can fall in a moment when the NPU is between calls; the average
  carries the contention.
- **RKNNLite:** the 3 run medians of `inference_us` per invocation.
- **Vendor:** per invocation, the median of its 200 self-reported `rknn_run`
  times.
- **Context:**
  - per call (`benchmark.py`): CPU, CPU frequency, DDR and NPU devfreq;
  - per arm and per foreground: residency deltas (cpufreq, DDR `dmc`, NPU
    devfreq, runtime PM);
  - thermal zones before and after each arm;
  - process lifetimes on CLOCK_MONOTONIC.

## Rules (implemented in `scripts/stream_corun.py --mode analyze`)

- **A valid STREAM invocation** has:
  - exit 0 and "Solution Validates";
  - 4 threads counted and array size 20,000,000;
  - its 4 threads bound one per core within CPUs 4–7.

  Only valid invocations count.
- **The separation rule (P1–P3):** each side has 3 values, the two ranges are
  disjoint in the predicted direction, and the ratio of the medians passes the
  threshold.
- **Verdicts:** each prediction or check is evaluated per pass. **PASS** only
  if it holds in both passes; missing evidence is a **FAIL**.

## Predictions (drafted before any STREAM run on the board)

- **P1, the NPU slows STREAM:** every CS Triad average-time rate lies below
  every S rate, and median(CS) / median(S) ≤ 0.98.
- **P2, STREAM slows the RKNNLite call:** every CN run median lies above every
  N run median, and the ratio of medians ≥ 1.02.
- **P3, STREAM slows the vendor `rknn_run`:** every CV invocation median lies
  above every V invocation median, and the ratio ≥ 1.02.

**Manipulation checks.** A failed check flags the predictions it guards as
confounded.
- **M1, overlap and placement:**
  - In CN and CV, ≥ 98% of the measured foreground's lifetime is covered by
    background STREAM process lifetimes, and every probed background STREAM
    has its threads bound as registered.
  - In CS, the background `benchmark.py` started ≥ 8 s before the first STREAM
    invocation, outlived the last one, and exited 0.
  - **Every arm:**
    - every NPU process is verified on CPUs 0–3;
    - `benchmark.py` outputs are all correct;
    - the vendor binary mapped `/usr/lib/librknnrt.so`;
    - every measured STREAM invocation is valid;
    - the tree is clean.
- **M2, NPU-side DVFS:** in N and CN, ≥ 95% of calls start with DDR at
  2736 MHz and the NPU at 950 MHz. Without this, a DVFS change could explain
  an NPU-side difference.
- **M3, A72 frequency during STREAM:** in S and CS, the A72 policy is at
  2208 MHz for ≥ 95% of the measured foreground (no throttling or governor
  difference between the two).

## Interpretation (fixed now)

- **Contention in a direction** is established iff that direction's
  prediction passes, with its manipulation checks valid. Its magnitude is
  reported as the ratio of medians per pass.
  - P1 for STREAM. Every kernel's ratio, average and best, is reported
    descriptively.
  - P2 and P3 for the NPU side.
- **P2 vs P3 (descriptive):**
  - P2's RKNNLite call includes ~11 ms of A53 host work (#24) as well as the
    device run.
  - P3's `rknn_run` is device-dominated.
  - A larger P3 ratio than P2's would point at the device side.
- **DVFS asymmetry:** STREAM holds DDR at its maximum. Any DDR-level
  difference between alone and co-run arms would favour the co-run NPU, so it
  can only shrink, never create, an NPU-side slowdown.
- **Coverage after this experiment:** the `memory_bandwidth` entry becomes
  "STREAM-reported CPU-side bandwidth + co-run interaction". The NPU's own
  bandwidth demand stays NOT measured.

## Disclosures: what was seen before this file

- **Capability checks (not data):**
  - the STREAM binary links the board's `libgomp`;
  - free memory was 4.9 GB;
  - the vendor binary matched its provenance;
  - bigcore thermal read ~50 °C idle.
- **Smoke 1 (not data, commit d2dfc43):** every arm once, shortened (1 STREAM
  invocation, `benchmark.py` 5 + 20 × 1, vendor 1 × 50 loops, CS background
  900 calls).
  - **STREAM Triad (average-time rate):** 7.29 GB/s alone vs 5.99 co-run
    (×0.82). Other kernels ×0.81–0.83.
  - **RKNNLite call:** 34.2 vs 37.2 ms (×1.085).
  - **Vendor `rknn_run`:** 22.5 vs 24.9 ms (×1.106).
  - **Duration:** one STREAM invocation took ~20 s.
  - **Overlap and placement checks:** all held.
- **What smoke 1 changed:**
  - **M3's interval:** the arm-level residency spanned CS's lead and tail, so
    M3 read 0.74. Every arm now also brackets its measured foreground with
    its own residency pair, and M3 uses that pair (commit a8df519).
  - **CS background:** grown from 2400 to 2800 calls, for margin over the
    measured ~20 s STREAM invocations.
- **Smoke 2 (not data, commit a8df519):** the same; ratios ×0.825 (Triad),
  ×1.090 (RKNNLite), ×1.089 (vendor). M3 read 0.99 in CS.
- **What did not change:** P1–P3, their thresholds, M1 and M2 were drafted
  before smoke 1 and are unchanged. The smokes' effects (~10–18%) are far
  past the thresholds. A reader should weigh the passes knowing the smokes
  were seen.

## Coverage — NOT measured

- **NPU bandwidth demand (bytes/s): NOT measured.** Only the interaction is.
- NPU execution time on the device: **NOT measured**.
- Where the contention sits (DRAM, interconnect, cache): not separated.
- Energy and power: NOT measured. Thermal state: not controlled, recorded
  only as sensor readings.
- Other STREAM thread counts, array sizes, NPU loads or placements: not
  measured here.
