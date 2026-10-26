# ResNet50 single-context bimodality — 2026-10-26 (issue #24)

Pre-registered in `docs/preregistration-resnet50-bimodality.md` (commit
5c26650, pushed before any measured run). The board ran unattended from
20:09:06Z to 20:16:07Z: 8 invocations (4 arms × 2 seeded passes), each
30 warm-up (cold-start arm: 0) + 200 measured calls × 3 runs, 4800 measured
calls in all. Every invocation recorded `git_commit` 5c26650 with a clean
tracked tree, passed the independent recomputation, and was valid as
registered.

`inference_us` is synchronous `RKNNLite.inference` **call wall time**, not NPU
execution time. CPU, DDR and NPU frequencies were observed per call, never
set; energy, power and thermal state are NOT measured.

## Headline

**#17's two call-time levels are the two CPU clusters.** Pinned to the A72
cluster, the call takes 25.9 / 26.3 ms; pinned to the A53 cluster,
33.7 / 33.7 ms (pass 1 / pass 2 medians). Each is unimodal and tight
(p5–p95 within ~1–2 ms). These match #17's ~26.5 and ~33.5 ms modes. Unpinned,
the scheduler put the submitting thread on an A72 core for all 1200 calls,
which ran at the fast level.

Two other routes into the >30 ms range were seen, each only in a few calls:
- **DDR at 1320 MHz on the A72:** 33–36 ms (22 cold-start calls, before DDR
  ramped to 2736 MHz).
- **A brief `ondemand` dip to 1008 MHz:** 30–33 ms (6 calls at a time).

The DDR route could not be tested as registered (P6 NOT TESTABLE).

| Arm | Affinity | Median (p1 / p2) | p5–p95 (p1) | Bimodal (p1 / p2) | CPU seen | Calls at policy max freq |
|---|---|---|---|---|---|---|
| U | none | 26.34 / 26.18 ms | 25.43–27.63 | no / no | CPU 4 (A72), every call | 600 / 594 |
| A72 | 4–7 | 25.92 / 26.27 ms | 25.40–27.08 | no / no | CPU 4 / CPU 5 | 594 / 594 |
| A53 | 0–3 | 33.65 / 33.73 ms | 33.54–34.29 | no / no | CPU 3 | 600 / 600 |
| A72c (cold) | 4–7 | 26.44 / 26.38 ms | 25.40–27.98 | no / no | CPU 6 | 600 / 600 |

Run medians (3 per invocation) span 25.68–26.51 ms for every A72-resident
invocation and 33.64–33.74 ms for both A53 invocations. All 4800 outputs
had max_abs_error 0.020383 (as in #17), within atol 0.06.

## Predictions

| | Rule (pre-registered) | Pass 1 | Pass 2 | Result |
|---|---|---|---|---|
| P1 | A72 arm not bimodal | Δ 1.09 ms | Δ 0.99 ms | **PASS** |
| P2 | A53 arm not bimodal | Δ 0.59 ms | Δ 0.61 ms | **PASS** |
| P3 | median(A72) < 30 ms ≤ median(A53) | 25.92 < 30 ≤ 33.65 | 26.27 < 30 ≤ 33.73 | **PASS** |
| P4 | Unpinned: ≤ 10% of A72-resident calls slow, ≤ 10% of A53-resident calls fast (groups ≥ 30) | A72 600 calls, 0.2% slow; A53 0 calls | A72 600, 1.2% slow; A53 0 | **PASS** (A72 group only) |
| P5 | Pinned arms: ≥ 90% of calls start at the policy maximum | A72 0.99, A53 1.00 | A72 0.99, A53 1.00 | **PASS** |
| P6 | DDR 1320 vs 2736 MHz: median difference ≥ 3 ms in groups with ≥ 10 calls at each level (after smoke 2) | no group testable | no group testable | **NOT TESTABLE** |
| P7 | (cluster, DDR level) predicts the mode in groups ≥ 30 calls (after smoke 2) | coverage 0.998 | coverage 0.997 | **PASS** |

Δ is the difference of the two-medians split's side medians; "bimodal"
needs Δ ≥ 3 ms and an empty valley (≤ 5% of calls). The closing rule
(`question_answered`) holds by both registered routes:
- **cluster alone:** P1–P4 PASS;
- **cluster and DDR level:** P7 PASS, its tested groups covering ≥ 99.7% of
  the cluster-resident calls.

**Limits on P4 and P6:**
- **P4** was tested on the A72 group only, because the unpinned thread never
  ran on an A53. It shows that unpinned calls on an A72 are fast. It does not
  show an unpinned A53 call being slow; the A53 arm shows that.
- **P6** could not be tested. The cold-start arm saw DDR at 1320 MHz for the
  first 10 (pass 1) and 12 (pass 2) calls. The registered rule excludes the
  first 5 calls as cold-start, which leaves 5 and 7 — below the registered
  minimum of 10. Descriptively, those calls had medians of 34.0 and 33.2 ms
  against 26.4 and 26.3 ms at 2736 MHz in the same invocations.

## Per-call placement and frequency

- **Placement held:** the submitting thread did not change CPU within any
  invocation (cpu_before = cpu_after, one CPU per invocation). Every recorded
  CPU lies inside the verified affinity; the verifier checks this per call.
- **CPU frequency:**
  - The policy was at its maximum before ≥ 99% of calls in every arm.
  - The exceptions: one burst of 6 consecutive calls in run 2 of three warm
    A72-resident invocations (A72 p1/p2, U p2). There the A72 policy read
    1008 MHz and calls took 29.8–32.8 ms. 6 calls (~180 ms) is about one
    200 ms `ondemand` sampling period: a single low-load sample, then back to
    the maximum.
- **DDR:**
  - In every warm arm, DDR read 2736 MHz before all 600 calls: the DDR ramp
    happened during warm-up.
  - In the cold-start arm, DDR read 1320 MHz before the first 10/12 calls
    (33–36 ms), then 2736 MHz (the next call: 25.8 / 26.7 ms).
  - `dmc` residency spent 7–11% of each invocation's interval at 1320 MHz:
    model load, warm-up, and the residency snapshots around the calls.
- **NPU:** 950 MHz before every call; 100% of each interval at 950 MHz.

**Derived, not measured:** a size for the host-side part of the call, under a
model where only CPU-bound work scales with 1 / frequency.
- **On the A72:** 1008 instead of 2208 MHz added ~4.4 ms. That puts the
  frequency-scaled work at ~3.7 ms per call at 2208 MHz, consistent with
  #18's estimate (~3–4 ms of host re-layout and transfer).
- **On the A53:** at 2016 MHz the call takes 7.5 ms longer than on the A72 at
  2208 MHz. That implies ~3× the A72's time for the same host work, more than
  Stage 3's 1.4–1.8× for MFCC and the inference call.
- **Caveat:** the input re-layout is memory-bound, and this model is an
  estimate, not an observation.

## Interpretation

1. **The bimodality is a host-side effect, and placement reproduces it
   exactly.**
   - The slow level is what the call costs with the submitting thread on an
     A53 (33.7 ms); the fast level is the A72 (26.2 ms). Both are stable to
     ±0.1 ms across runs and passes.
   - Under pinning, neither cluster is bimodal. So in #17, the per-repeat
     switching between ~26.5 and ~33.5 ms fits the scheduler placing the
     calling thread on one cluster or the other per arm execution.
   - It also explains #17's one arm-3 execution whose two contexts sat in
     different modes: two threads, two clusters.
2. **The A53 is the likelier cause of #17's slow repeats than DDR, but this
   run does not decide it.**
   - DDR at 1320 MHz also puts an A72 call at ~33–35 ms, near the A53 level.
   - #17's 1 Hz sampler read DDR at 2736 MHz in every window of its slow
     invocation. Here, DDR ramped to 2736 MHz within the first ~12 calls of a
     cold start and stayed there in every warm arm.
   - Both facts favour placement for #17, weakly: #17 did not record
     placement, and this run never saw the unpinned thread on an A53.
3. **Unpinned placement was A72 in this boot.** With EAS on (`cpu_capacity`
   442 vs 1024), the thread's utilization kept it on the big cluster for all
   1200 unpinned calls. This experiment does not establish what conditions
   send it to an A53 (#17 ran from a worker thread per arm execution; this
   ran from the main thread).
4. **CPU frequency matters, but `ondemand` keeps it at maximum.** The host
   part of a ~26 ms call keeps load above `up_threshold` 25. The rare
   one-sample dips (to 1008 MHz) cost ~4–6 ms per call while they last.
5. **#17's DVFS conclusion stands, refined.** NPU devfreq never moved. DDR
   devfreq did move, but only before the ramp; once ramped it held at
   2736 MHz under a single-context load.

**#24 is answered** by the registered rule. One residual is filed as a
follow-up, #41: the DDR route (P6 untestable), which needs enough low-DDR
calls on a fixed CPU. Holding DDR at a fixed level needs a pinned `dmc`
governor, and so sudo.

## Deviations and disclosures

- **Before the pre-registration** (all disclosed in it, none data):
  - capability probes of the scheduler and governors;
  - a regenerated tolerance justification (no RKNN rebuilt; input and
    reference byte-identical to the board's);
  - two tooling smokes. Smoke 1 led to the per-call DDR/NPU reads. Smoke 2
    led to the A72c arm and P6/P7, which are retrodictions of smoke 2.
- **Start guard:** the first `run-all` attempt was refused by the script's own
  guard before anything ran. Its `pgrep -f scripts/benchmark.py` matched the
  launching ssh command line, which contained that string (an MD5 check). The
  run was started from a separate ssh command; no measured call had been
  made.
- **Keeper and audio:** one keeper ssh session was held from before the start
  until after the end. The user audio units were stopped before the start and
  restored after the end; the greeter's PipeWire pair ran throughout.
  - Nobody connected between 20:09:06Z and the status check at 20:20:21Z.
- **No measured run failed; nothing was re-run.**

## Coverage — NOT measured

- **NPU execution time on the device: NOT measured.** `inference_us` is call
  wall time.
- DDR bandwidth (bytes/s): NOT measured (issue #20 measures STREAM-reported
  CPU-side bandwidth and the co-run interaction).
- Energy and power: NOT measured. Thermal state: NOT measured.
- Thread migration inside a call: not observed (bracketing reads only; no
  CPU change was seen between them).
- The causal role of DDR or CPU frequency: not established; governors
  uncontrolled, association only.
- Placement of an unpinned thread on an A53: not observed in this run.
- Multi-context arms (#17 arms 3–5): not re-run.

## Provenance

- **Code:** branch `feature/resnet50-bimodality` at 5c26650 on the board
  (synced by git bundle), tracked tree clean for all 8 invocations.
  Script MD5s were checked against the host checkout before the run.
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`, one boot (2026-10-26 19:41:43).
  - Governors: `ondemand` (CPU), `dmc_ondemand` (DDR), `rknpu_ondemand` (NPU),
    all uncontrolled.
  - 1-minute load average at each invocation's start: 0.12–0.36.
- **Model and runtime:** `artifacts/resnet50_rk3576.rknn` SHA256
  `0f754bf5…df120`, input `e912d821…a394c`, reference `d1ea19f0…c405e`,
  tolerance basis `6f340045…fc892` (atol 0.06, rtol 0). librknnrt 2.3.2 at
  `/usr/lib/librknnrt.so`, SHA256 `d31fc19c…738e8`; core mask 0 requested.
- **Evidence:** gitignored, pulled to the host.
  - `results_board_rn50_bimodality_runs/`: per invocation `rknn_summary.json`
    (schema 1.3: requested and verified affinity, cpufreq snapshots),
    `rknn_samples.jsonl` (per-call placement and frequencies), residency
    snapshots and delta, and the run log; plus `schedule.txt`.
  - `results_board_rn50_bimodality/`: progress log, audio-daemon snapshots,
    both smokes, and `report.json`.
- **Analysis:** `scripts/resnet50_bimodality_analyze.py` (stdlib).
  `recompute_summary.py` passes on all 8 invocations.
