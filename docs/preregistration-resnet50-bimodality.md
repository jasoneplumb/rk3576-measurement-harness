# Pre-registration: bimodal single-context ResNet50 call time (issue #24)

Committed and pushed before any measured run. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed run is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, committed addendum.

## Question and scope

In #17 (`docs/results-multicontext-resnet50.md`), single-context ResNet50
call time on the board was bimodal: per-repeat p50 sat at either ~26.5 ms or
~33.5 ms. A 1 Hz sysfs sampler in invocation 2 read NPU 950 MHz and DDR
2736 MHz in every measured window, so sampled devfreq did not explain it.
The leading hypothesis (#24) is host-side:
- **placement:** the submitting thread runs on the A72 or the A53 cluster;
- **CPU frequency:** `ondemand` sets the speed of the host-side part of the call.

This experiment pins the submitting process to each cluster and records, per
call, the CPU the thread is on and the frequencies around it.

- **No sudo.** Affinity is set with `sched_setaffinity` and verified via
  `/proc/self/status` `Cpus_allowed_list`.
- **No governor is controlled.** CPU frequency (`ondemand`), DDR (`dmc_ondemand`)
  and NPU (`rknpu_ondemand`) devfreq are observed, never set.
- `inference_us` is synchronous `RKNNLite.inference` **call wall time**, never
  NPU execution time.
- Energy, power and thermal state are NOT measured.

## Device under test (fixed for all runs)

- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12 vendor image, kernel
  `6.1.84-13-rk2410-nocsf`. All runs happen in one boot (booted
  2026-10-26 19:41:43 by `uptime -s`).
- **Peripherals:** Wi-Fi associated. USB: optical mouse, Synaptics touchpad
  module, IBM USB keyboard, reSpeaker XVF3800 (idle). HDMI and ES8388 audio
  cards present, unused.
- **Audio daemons:** the user audio units (PipeWire, WirePlumber) are stopped
  for the whole run (`scripts/kws_stage6_board.sh audio-stop`), held by one
  keeper ssh session, and restored afterwards. The greeter's Debian-gdm
  PipeWire pair keeps running; it cannot be stopped without sudo.
- **Scheduler and governors (capability probe, below):**
  - EAS is on (`sched_energy_aware` = 1); `cpu_capacity` is 442 (A53, CPUs
    0–3) and 1024 (A72, CPUs 4–7).
  - CPU governor `ondemand` on both policies: `sampling_rate` 200 ms,
    `up_threshold` 25, `sampling_down_factor` 10, `io_is_busy` 1. Maxima are
    2016 MHz (A53) and 2208 MHz (A72); the minimum is 408 MHz.
  - DDR: `dmc_ondemand`, `upthreshold` 40, `downdifferential` 20; levels 534,
    1320, 1968 and 2736 MHz. It read 38% load at 1320 MHz with the board idle.
  - NPU: `rknpu_ondemand`, maximum 950 MHz.

## Software (fixed)

- **Code:** the runs execute at the commit that adds this file, on the
  board's checkout synced by git bundle (tracked tree clean). Each run records
  `git_commit` and `git_dirty`.
- **Model:** `artifacts/resnet50_rk3576.rknn`, SHA256 `0f754bf5…df120`, the
  #17 measured artifact (not rebuilt).
  - Input: `e912d821…a394c`. Reference: `d1ea19f0…c405e`.
  - Contract as #17: atol 0.06, rtol 0, finite outputs and matching element
    count. The tolerance basis is `artifacts/resnet50_tolerance_justification.json`
    (`6f340045…fc892`).
- **Runtime:** librknnrt 2.3.2 at `/usr/lib/librknnrt.so`, SHA256
  `d31fc19c…738e8`; RKNN-Toolkit-Lite2 2.3.2; requested NPU core mask 0.
- **Harness:** `scripts/benchmark.py --backend rknn --record-placement`, with
  `--cpus` per arm. `scripts/resnet50_bimodality_board.sh` drives the arms.

## Arms

| Arm | Affinity (requested = verified) | Warm-up | Purpose |
|---|---|---|---|
| U | none (CPUs 0–7) | 30 | the #17 condition, unpinned |
| A72 | 4–7 | 30 | big cluster |
| A53 | 0–3 | 30 | LITTLE cluster |
| A72c | 4–7 | **0** | cold start: measured calls begin at the DDR level idle left (added after smoke 2) |

Every arm runs 200 measured calls × 3 runs per invocation.
- **Per-call reads:** placement and frequency fields are read just before and
  just after each timed call, outside it.
- **Residency:** a `scripts/residency.py` snapshot is taken before and after
  every invocation; the delta is descriptive.

**Schedule.**
- **Order:** two passes, with the arms shuffled per pass by
  `random.Random(24 * 10 + pass)`. The second pass is the independent repeat.
  - Pass 1: A53, A72c, A72, U
  - Pass 2: A72c, A72, U, A53
- **Settle:** 30 s before each arm.
- **Execution:** unattended (`scripts/resnet50_bimodality_board.sh run-all`).
  Nobody connects to the board between the start and the computed end time.

## Measurands

- **Per call:**
  - `inference_us` (call wall time);
  - `cpu_before`/`cpu_after` (`/proc/thread-self/stat` field 39);
  - `cpu_khz_before`/`_after` (that CPU's policy `scaling_cur_freq`);
  - `ddr_hz_before`/`_after` and `npu_hz_before`/`_after` (devfreq `cur_freq`).
- **Residence:** a call is resident in a cluster when `cpu_before` and
  `cpu_after` are both in it, and *migrated* otherwise. Migration inside a call
  is not observed.
- **Per invocation:** the summary and its independent recomputation
  (`recompute_summary.py`). The recomputation also checks every recorded CPU
  against the verified affinity.
- **Validity of a run:**
  - all outputs correct, and the summary recomputes;
  - clean tree, placement recorded;
  - affinity, warm-up / iterations / repeats and model/input/reference SHA256
    as registered.

  An invalid run is reported as such. Its predictions are still evaluated.

## Rules (implemented in `scripts/resnet50_bimodality_analyze.py`)

- **Bimodality (per arm, per pass, over its 600 calls):**
  1. Split the sorted call times at the optimal two-medians (L1) split, with
     each side holding ≥ 5% of the calls.
  2. The arm is **bimodal** iff the two sides' medians differ by ≥ 3 ms, and
     ≤ 5% of all calls lie in the middle half of the interval between them.

  L1, not squared error, so a few very long calls cannot capture the split.
- **Mode:** a call is *slow* if `inference_us` ≥ 30,000 µs, and *fast*
  otherwise. 30 ms is the midpoint of #17's two modes.
- **Verdicts:** each prediction is evaluated per pass.
  - **PASS** only if it holds in both passes;
  - **FAIL** if it fails in either pass, or its evidence is missing;
  - **NOT TESTABLE** when no pass fails but a pass lacks a large enough group.

## Predictions

**Primary: drafted before any smoke run and unchanged by them.**

- **P1:** the A72 arm is not bimodal.
- **P2:** the A53 arm is not bimodal.
- **P3, placement sets the mode:** median(A72) < 30 ms ≤ median(A53).
- **P4, unpinned call mode follows the cluster:**
  - in U, among A72-resident calls, at most 10% are slow;
  - among A53-resident calls, at most 10% are fast;
  - a group with fewer than 30 calls in a pass is not tested.
- **P5, CPU frequency held at maximum:** in the A72 and A53 arms, ≥ 90% of
  calls start with their policy at its maximum frequency. Rationale: the
  host-side share of a ~30 ms call keeps load above `up_threshold`, and
  `sampling_down_factor` holds the maximum.

**Secondary: formulated after tooling smoke 2 (below); weigh accordingly.**
These use DDR levels 1320 MHz (low) and 2736 MHz (high) as read just before the
call. Resident calls only; A72c's first 5 calls of each run are cold-start and
excluded.

- **P6, DDR level sets call time within a cluster:** in every (arm, cluster)
  group with ≥ 10 calls at each DDR level, median(low) − median(high) ≥ 3 ms.
- **P7, cluster and DDR level together predict the mode:** in every
  (arm, cluster, DDR level) group with ≥ 30 calls, ≥ 90% of calls are in the
  predicted mode:
  - A72 at the high level: fast;
  - A72 at the low level: slow;
  - A53 at either level: slow.

  The 1968 and 534 MHz levels carry no prediction.

## Interpretation (fixed now)

- **#24 is answered** when either:
  - **cluster alone** explains the bimodality: P1–P4 all PASS; or
  - **cluster and DDR level together** do: P7 PASS, with its tested groups
    covering ≥ 90% of the cluster-resident calls in every pass.

  The analysis reports this as `question_answered`.
- **The DDR level is observed, not manipulated:** the governors stay
  uncontrolled, without sudo.
  - So P6/P7 can establish an *association* between DDR level and call time,
    not its cause.
  - If the bimodality survives CPU pinning (P1 or P2 FAIL), a governor-pinned
    arm becomes a documented follow-up issue, as the requester specified. It
    would manipulate the DDR and CPU frequencies directly, and needs sudo.
- **A failed answer:** if neither route answers the question, the residual
  unknown is documented and a follow-up issue filed.

## Disclosures: what was seen before this file

- **Capability probes (not data):** the scheduler and governor settings above,
  read from sysfs and procfs without root.
- **Tolerance basis:** the board lacked
  `artifacts/resnet50_tolerance_justification.json`.
  - It was regenerated on the host by `scripts/prepare_resnet50.py` in
    `rkbase-convert`; no RKNN was rebuilt.
  - The regenerated input and reference are byte-identical to the board's
    (SHA256 above), and the justification states atol 0.06, rtol 0 and
    simulator deviation 0.012908, as #17 recorded.
- **Smoke 1 (not data, commit 967c484):** U, A72 and A53, 5 warm-up + 20 calls
  × 1 run each.
  - **U:** ran on CPU 5, median ~25.9 ms.
  - **A72:** CPU 4, ~26.5 ms.
  - **A53:** CPU 1, ~33.8 ms; its first 4 measured calls took ~42 ms.
  - **CPU frequency:** every call started at its policy's maximum.
  - **DDR:** the per-invocation residency showed it spread over 1320, 1968
    and 2736 MHz.
- **What smoke 1 changed:** `--record-placement` gained per-call DDR and NPU
  devfreq reads (commit 12dfeb3). #17's devfreq sampling was 1 Hz and not
  call-synchronous.
- **Smoke 2 (not data, commit 12dfeb3):** the same protocol.
  - **U** (CPU 6) and **A72** (CPU 6): ~33.5 ms for the first 13–15 calls with
    DDR at 1320 MHz, then ~26.5 ms once DDR read 2736 MHz.
  - **A53** (CPU 0): ~42 ms for 6 calls at DDR 1320 MHz, then ~33.5–34 ms at
    2736 MHz.
  - **NPU:** 950 MHz on every call. **CPU:** maximum on every call.
- **What smoke 2 changed:**
  - arm A72c, predictions P6 and P7, and the closing rule's cluster-and-DDR
    route were added;
  - P1–P5, the bimodality rule and the 30 ms split were drafted before smoke
    1 and are unchanged.
  - Smoke 2 shows that DDR level alone can produce two levels about 7 ms
    apart on one A72. So P1 may fail even if placement matters, and P6/P7 are
    retrodictions of smoke 2, not independent tests of it.
- **Mismatch with #17:** #17's 1 Hz sampler read DDR at 2736 MHz throughout
  its slow invocation. This file does not resolve that mismatch; the
  per-call reads here are the test.

## Coverage — NOT measured

- NPU execution time on the device: **NOT measured**. `inference_us` is call
  wall time.
- DDR bandwidth (bytes/s): NOT measured here; issue #20 measures STREAM-reported
  CPU-side bandwidth and the co-run interaction.
- Energy and power: NOT measured. Thermal state: NOT measured.
- Thread migration inside a call: not observed (only bracketing reads).
- The causal role of any frequency: not established (governors uncontrolled;
  association only).
- Multi-context arms (#17 arms 3–5): not re-run.
