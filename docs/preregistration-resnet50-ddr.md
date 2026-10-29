# Pre-registration: DDR dmc level as a second route to the ~33.5 ms ResNet50 call (issue #41)

Committed and pushed before any measured run. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed run is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, committed addendum.

## Question and scope

#24 (`docs/results-resnet50-bimodality.md`) answered #17's bimodality: the two
call-time levels are the two CPU clusters (A72 ~26.2 ms, A53 ~33.7 ms). One
route into the slow range stayed untested: **DDR at 1320 MHz on an A72**. The
evidence so far is 22 cold-start calls at 33–36 ms before `dmc_ondemand`
ramped to 2736 MHz, plus a tooling smoke (not data). The registered P6 was NOT
TESTABLE: after the 5-call cold-start exclusion, only 5 and 7 low-DDR calls
remained, below the 10-call minimum, and in every warm arm DDR read 2736 MHz
before all 600 calls.

This experiment manipulates the DDR level directly: the `dmc` devfreq is
pinned at 1320 and at 2736 MHz while the submitting process is pinned to the
A72 cluster at a fixed CPU frequency. That turns #24's association into a
cause — or cleanly refutes it.

- `inference_us` is synchronous `RKNNLite.inference` **call wall time**, never
  NPU execution time.
- The DDR level read per call is the devfreq `cur_freq`, read just before and
  just after each timed call, outside it (`--record-placement`).
- Energy, power and thermal state are NOT measured.

## Method decision (#41 options)

Issue #41 offered two methods. **Option 1, the governor-pinned arm, is
registered here.** #24's pre-registration already recorded the requester
specifying it as the follow-up ("a governor-pinned arm becomes a documented
follow-up issue, as the requester specified"), and it is the only option that
establishes cause. **Option 2 (repeated cold starts, no sudo) is rejected:**
it stays an association, confounded with time-since-start, and #24's
cold-start arm showed the ramp completes within ~10–12 calls, so the yield per
invocation is small.

**sudo scope.** sudo is used only to write these sysfs files, and to restore
them afterwards:

- `/sys/class/devfreq/dmc/min_freq` and `/sys/class/devfreq/dmc/max_freq`
- `/sys/devices/system/cpu/cpufreq/policy4/scaling_governor`

The `dmc` **governor is not changed** (`dmc_ondemand` stays): pinning
`min_freq = max_freq` at a level leaves the governor a single choice. The
unattended run requires non-interactive sudo for exactly those writes
(`scripts/resnet50_ddr_board.sh sudo-check` verifies before anything starts).
Original values are saved before the first change and restored when the run
ends, succeeds or fails.

## Device under test (requirements, fixed for all runs)

- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12 vendor image, kernel
  `6.1.84-13-rk2410-nocsf`. All runs happen in one boot; the boot time is
  recorded by the run.
- **Audio daemons:** the user audio units (PipeWire, WirePlumber) are stopped
  for the whole run (`scripts/kws_stage6_board.sh audio-stop`), held by one
  keeper ssh session, and restored afterwards — the #24 background.
- **DDR levels (capability probe under #24):** 534, 1320, 1968 and 2736 MHz
  under `dmc_ondemand` (`upthreshold` 40, `downdifferential` 20). The 534 and
  1968 MHz levels carry no prediction and are not pinned.
- **CPU:** A72 policy (`policy4`, CPUs 4–7, maximum 2208 MHz) set to the
  `performance` governor for the whole run, restored afterwards. This removes
  #24's rare one-sample `ondemand` dips (6 calls at 1008 MHz) as a confound.
  The A53 policy is untouched. The NPU governor (`rknpu_ondemand`) is
  untouched and observed per call.
- **Execution:** unattended (`scripts/resnet50_ddr_board.sh run-all`,
  detached). Nobody connects to the board between the start and the computed
  end time.

## Software (fixed)

- **Code:** the runs execute at the commit that adds this file (or a later
  commit that changes no registered rule), on the board's checkout synced by
  git bundle, tracked tree clean. Each run records `git_commit` and
  `git_dirty`.
- **Model:** `artifacts/resnet50_rk3576.rknn`, SHA256 `0f754bf5…df120`, the
  #17/#24 measured artifact (not rebuilt).
  - Input: `e912d821…a394c`. Reference: `d1ea19f0…c405e`.
  - Contract as #24: atol 0.06, rtol 0, finite outputs and matching element
    count; basis `artifacts/resnet50_tolerance_justification.json`
    (`6f340045…fc892`).
- **Runtime:** librknnrt 2.3.2 at `/usr/lib/librknnrt.so`; RKNN-Toolkit-Lite2
  2.3.2; requested NPU core mask 0.
- **Harness:** `scripts/benchmark.py --backend rknn --record-placement
  --cpus 4-7`. `scripts/resnet50_ddr_board.sh` drives the arms and the dmc
  pin.

## Arms

All arms: CPU affinity 4–7 (A72, verified), 30 warm-up, 200 measured calls ×
3 runs per invocation.

| Arm | dmc pin (min = max) | Purpose |
|---|---|---|
| D1320 | 1320 MHz | the low level, warm — the untested route |
| D2736 | 2736 MHz | the high level, warm — the #24 warm condition, now held by force |
| DO | none (`dmc_ondemand`, original min/max restored) | control: the manipulation apparatus does not disturb the #24 baseline |

**Manipulation (per arm, before its settle):**
1. write `min_freq` = 534 MHz (the lowest level, always legal);
2. write `max_freq` = the arm's level; then `min_freq` = the arm's level
   (DO instead restores the saved original `max_freq`, then `min_freq`);
3. settle 30 s;
4. read `cur_freq`; a pinned arm whose `cur_freq` differs from its level is
   **not run** — it is logged as a manipulation failure and the schedule
   continues.

The dmc governor, min/max and cur_freq are snapshotted to JSON before and
after every invocation (`dmc_pre.json` / `dmc_post.json`).

**Schedule.** Two passes, the arms shuffled per pass by
`random.Random(41 * 10 + pass)`; the second pass is the independent repeat.
- Pass 1: D2736, DO, D1320
- Pass 2: DO, D1320, D2736

A `scripts/residency.py` snapshot is taken before and after every invocation;
the delta is descriptive.

## Measurands

- **Per call** (as #24): `inference_us`; `cpu_before`/`cpu_after`;
  `cpu_khz_before`/`_after`; `ddr_hz_before`/`_after` and
  `npu_hz_before`/`_after`.
- **Per invocation:** the summary and its independent recomputation
  (`recompute_summary.py`), the dmc snapshots, the residency delta.
- **Validity of a run** (extends #24's):
  - all outputs correct, and the summary recomputes;
  - clean tree, placement recorded;
  - affinity 4–7, 30/200/3, and model/input/reference SHA256 as registered;
  - `policy4` governor reads `performance` in the summary's `cpufreq_pre`
    **and** `cpufreq_post`;
  - **pin held** (pinned arms only): every call's `ddr_hz_before` and
    `ddr_hz_after` equal the arm's level. A pin that did not hold is a failed
    manipulation: the run is invalid, not a prediction outcome.

  An invalid run is reported as such. Its predictions are still evaluated.

## Rules (implemented in `scripts/resnet50_ddr_analyze.py`)

- **Bimodality:** the #24 registered rule, unchanged (two-medians L1 split;
  bimodal iff the side medians differ by ≥ 3 ms and ≤ 5% of calls lie in the
  middle half between them).
- **Mode:** *slow* iff `inference_us` ≥ 30,000 µs (the #17 midpoint),
  unchanged.
- **Verdicts:** per pass; **PASS** only if a prediction holds in both passes,
  **FAIL** if it fails in either or its evidence is missing, **NOT TESTABLE**
  when no pass fails but a pass lacks the evidence to test.

## Predictions

Drafted before any run of this protocol. P1/P3 are informed by #24's 22
cold-start calls (disclosed below); they are predictions of the manipulated
condition, which no run has yet produced.

- **P1, DDR level sets call time:** median(D1320) − median(D2736) ≥ 3 ms.
- **P2, pinned arms unimodal:** neither D1320 nor D2736 is bimodal.
- **P3, DDR reproduces the modes:** median(D1320) ≥ 30 ms and
  median(D2736) < 30 ms.
- **P4, control unchanged:** in DO, ≥ 95% of calls read DDR 2736 MHz just
  before the call, and median(DO) < 30 ms.
- **P5, CPU frequency fixed:** in every arm, ≥ 99% of calls start with the
  A72 policy at 2208 MHz (the `performance` governor held).

## Interpretation (fixed now)

- **#41 is answered** when all six invocations are valid and P1 and P3 each
  resolve to PASS or FAIL in both passes. The analysis reports this as
  `question_answered`.
  - **P1 PASS and P3 PASS:** the DDR level is a second, causal route into the
    ~33.5 ms range on an A72.
  - **P1 PASS, P3 FAIL:** the DDR level causes a ≥ 3 ms slowdown but does not
    alone reproduce the slow mode (reported as `effect_without_mode`).
  - **P1 FAIL:** the DDR association in #24's cold starts was not causal at
    these levels; the cold-start slowdown needs another explanation
    (documented as a residual, new issue).
- **This experiment does not re-decide #17.** #17's slow repeats remain
  placement-favoured (#24's finding); a P1/P3 PASS confirms the DDR route is
  *possible*, not that #17 took it.
- **Relevance to #20:** a P1 PASS quantifies, under manipulation, what a DDR
  level drop costs an A72-submitted call — context for co-run interactions
  where CPU-side traffic moves `dmc_ondemand`.
- **A failed answer:** if any invocation is invalid, the residual unknown is
  documented and a follow-up issue filed.

## Disclosures: what was seen before this file

- **All of #24** (`docs/results-resnet50-bimodality.md`): in particular the
  cold-start arm's 22 calls at DDR 1320 MHz taking 33–36 ms on an A72
  (descriptive medians 34.0 / 33.2 ms vs 26.4 / 26.3 ms at 2736 MHz in the
  same invocations), and smoke 2's ~33.5 ms calls at 1320 MHz. P1 and P3
  retrodict those observations; the manipulation is what is new.
- **No smoke of this protocol has run.** A tooling smoke
  (`resnet50_ddr_board.sh smoke`, 5 warm-up + 20 calls × 1 run per arm) is
  allowed before the measured run; it is not data and will be disclosed in
  the results document, with any tooling change it causes committed before
  `run-all`.
- **Capability facts** (probes under #24, not data): the dmc levels and
  governor parameters quoted above; `policy4` maximum 2208 MHz.

## Coverage — NOT measured

- NPU execution time on the device: **NOT measured**. `inference_us` is call
  wall time.
- DDR bandwidth (bytes/s): NOT measured (#20 measures STREAM-reported
  CPU-side bandwidth and the co-run interaction).
- Energy and power: NOT measured. Thermal state: NOT measured.
- Thread migration inside a call: not observed (bracketing reads only).
- The 534 and 1968 MHz dmc levels: not pinned, no prediction.
- A53 behaviour under a pinned dmc: not measured (all arms are A72-pinned).
- Why `dmc_ondemand` holds 2736 MHz under this load (the governor's input
  signal): not measured; only its `cur_freq` is read.
