# Pre-registration: per-call compute, memory, synchronization and data-movement limits (issue #104)

> **DRAFT, NOT REGISTERED.** Placeholders `{{…}}` wait for the board smoke (#104 Phase 1, PR #105). Nothing here is fixed until this file is completed and merged.

Merged before any measured run. The rules here are fixed. A result outside a
prediction is a finding, never a cue to adjust the protocol. A failed
invocation is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, merged addendum.

## Question and scope

For each workload on the ROCK 4D (RK3576), how much of one inference call is
limited by:

- **compute:** NPU arithmetic throughput;
- **memory:** NPU-side DRAM bandwidth or latency during execution;
- **synchronization:** submit, completion and wakeup cost per call,
  independent of work size;
- **data movement:** host↔NPU-buffer copy, layout/dtype conversion and cache
  maintenance outside the NPU run?

#41 showed the DDR level is a causal route into the ResNet50 call (+7.03 /
7.31 ms at 1320 MHz), but its boundary was `RKNNLite.inference` call wall time,
so the cost could sit in NPU execution or in the host path. #20 showed
CPU↔NPU interference in both directions, with its route unresolved (knowledge
map, backlog rank 5). No DMC PMU is exposed. The answer here comes from
**manipulating clocks per phase**, not from new counters.

**Claims discipline:**
- `run_duration` is **driver-reported** (`rknn_query(RKNN_QUERY_PERF_RUN)`,
  µs). It is never called measured accelerator time.
- Wall phases (`t_set`, `t_run`, `t_get`) are host `CLOCK_MONOTONIC_RAW` times
  around single C API calls.
- A devfreq `cur_freq` is the **requested** level. The SCMI clock tree showed
  `scmi_clk_npu` at 200 MHz while devfreq read 500 MHz (issue #104,
  feasibility). Whether a pin acts in hardware is shown **behaviourally**
  (M1, M2), never assumed from `cur_freq`.
- The C probe is a different call path from `RKNNLite.inference` (#41) and
  from `rknn_benchmark` (#18, #20). Its absolute times are not compared with
  theirs as like for like.
- Energy, power and thermal state are NOT measured.

## Operational definitions (each is a manipulation, not a label)

Per call, `scripts/rknn_phase_probe.c` records:

| Phase | Normal I/O | Zero-copy I/O |
|---|---|---|
| `t_set` | `rknn_inputs_set` (float32 NCHW in; the runtime converts) | `memcpy` of the pre-converted native-layout input into the `rknn_create_mem` buffer + `rknn_mem_sync(TO_DEVICE)` |
| `t_run` | `rknn_run` wall | `rknn_run` wall |
| `t_get` | `rknn_outputs_get` (`want_float`, preallocated) | `rknn_mem_sync(FROM_DEVICE)` on the native-layout output |
| `run_duration` | driver-reported, read after the call | same |

| Limit | Defined as | Manipulation that isolates it |
|---|---|---|
| compute | the component of `run_duration` ∝ 950 / f_NPU (coefficient b) | NPU pin 300 / 500 / 700 / 950 MHz at fixed DDR and CPU |
| memory | the component of `run_duration` ∝ 2736 / f_DDR (coefficient c) | DDR pin 1320 / 1968 / 2736 MHz{{DDR534_TEXT}} at fixed NPU and CPU |
| NPU-fixed (unattributed) | the intercept a of `run_duration` | driver-reported time that scales with neither clock |
| synchronization | `t_run − run_duration` per call; plus the near-empty anchor's fixed cost | invariant to NPU/DDR (M3); sensitivity to A72 2208 vs 1008 MHz |
| data movement | `t_set + t_get` per call; normal minus zero-copy | zero-copy mode; sensitivity to DDR and CPU clocks |

Fit per workload and phase, on cell values over the NPU × DDR grid:

  t = a + b·(950 / f_NPU) + c·(2736 / f_DDR)

with an interaction model `t = a + b·x + c·y + d·x·y` fitted alongside to test
additivity. Reference point: NPU 950 / DDR 2736 / A72 2208 MHz (x = y = 1).

## Device under test (fixed for all invocations)

- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12 vendor image, kernel
  `6.1.84-13-rk2410-nocsf`. **All invocations happen in one boot**; each
  records `/proc/sys/kernel/random/boot_id`.
- **Clock domains (levels from the #104 feasibility probe):**
  - NPU devfreq `27700000.npu`, `rknpu_ondemand`, 300–950 MHz (8 levels).
  - DDR devfreq `dmc`, `dmc_ondemand`: 534 / 1320 / 1968 / 2736 MHz.
  - A72 `policy4` (CPUs 4–7), `ondemand`, maximum 2208 MHz.
  - A53 `policy0` (CPUs 0–3): untouched, recorded.
- **Pinning:** per clock cell, `min_freq = max_freq` on the NPU and `dmc`
  devfreq and `scaling_min_freq = scaling_max_freq` on `policy4`. No governor
  is changed; min = max leaves each one a single choice. Writes are via
  `sudo -n tee` to exactly those six files, and the originals are saved before
  the first write and restored on exit (success, failure or signal).
- **Background:** the user audio units are stopped for the session
  (`scripts/kws_stage6_board.sh audio-stop`) and restored afterwards, as #24.
  The run is unattended (`scripts/limits_board.sh run-all`, detached). Nobody
  connects to the board between the start and the computed end time.

## Software and artifacts (fixed)

- **Code:** the session runs at the merge commit of this file (or a later
  commit that changes no registered rule), from a detached checkout synced by
  git bundle, tracked tree clean. Every invocation records `git_commit` and
  `git_dirty`.
- **Probe:** `artifacts/rknn_phase_probe`, built on the board by
  `scripts/limits_board.sh build` (`scripts/build_rknn_phase_probe.sh`: gcc
  12.2.0, `-std=gnu11 -O2`, linked against `/usr/lib/librknnrt.so`). Its
  provenance file records the source, header, binary and library SHA256. Every
  invocation records the probe's SHA256; all must be equal.
- **Runtime:** librknnrt 2.3.2 at `/usr/lib/librknnrt.so`, SHA256
  `d31fc19c…738e8`. Requested NPU core mask 0 (`rknn_set_core_mask`).
- **Per invocation:** 30 warm-up + 200 measured calls × 3 runs, one process,
  one context (project defaults). The two passes are the independent repeat.

{{WORKLOAD_TABLE}}

## Grid and invocations

A **clock cell** is one (NPU, DDR, A72) pin. Inside a cell, every invocation
runs back to back after one pin and one settle (10 s).

| Cells | Invocations per cell |
|---|---|
| NPU {300, 500, 700, 950} × DDR {{DDR_SET}} at A72 2208 ({{N_GRID}} cells) | every workload, normal I/O, COLLECT_PERF on, submitter on CPUs 4–7 |
| reference cell 950 / 2736 / 2208 (one of the above) | additionally: every workload with COLLECT_PERF **off**; every workload in **zero-copy**; ResNet50 on CPUs 0–3 alone (`q2_alone`) and with STREAM on CPUs 4–7 (`q2_corun`) |
| 950 / {{LOW_DDR}} / 2208 (the low DDR extreme) | additionally: every workload in zero-copy |
| 950 / 2736 / **1008** | every workload, normal I/O, COLLECT_PERF on, CPUs 4–7 |

That is {{N_PER_PASS}} invocations per pass, {{N_TOTAL}} in all.

- **Q2's co-run** repeats #20's placement: the probe on the A53 cluster
  (CPUs 0–3); the unmodified STREAM 5.10 binary (`artifacts/stream`,
  `979f39a2…4b48`) with `OMP_NUM_THREADS=4`, `OMP_PROC_BIND=close`,
  `OMP_PLACES=cores` on CPUs 4–7, back to back, started 3 s before the probe
  and stopped after it.
- **Order:** `scripts/limits_analyze.py schedule --seed 104{{DDR534_FLAG}}`.
  Each pass shuffles the cell order, then each cell's invocations, with
  `random.Random(104 * 10 + pass)`.
- **Estimated duration:** {{DURATION}}.

## Measurands

- **Per call:** `t_set`, `t_copy` (zero-copy), `t_run`, `t_get` in µs on
  `CLOCK_MONOTONIC_RAW`; `run_duration` (driver-reported, µs); the calling
  CPU, its `scaling_cur_freq`, and the NPU and DDR `cur_freq`, read just
  before and just after the call, outside it; the output check (element count,
  finiteness, tolerance or top-1).
- **Per invocation:** the probe's `meta.json` (runtime and driver versions,
  normal and native tensor attributes, flags, affinity, clock resolution),
  `clocks_pre.json` / `clocks_post.json` (governor, min, max and cur of all
  three pinned domains, the A53 policy, and `soc-thermal`), and
  `provenance.json` (SHA256 of model, input, reference, probe and library; git
  state; boot id; co-run flag).

## Validity rules (implemented in `scripts/limits_analyze.py`)

An invocation is **valid** only if all of these hold:

- every output passes its check, and `meta.json` says so;
- tracked tree clean;
- 30 / 200 / 3, and exactly runs 0–2 × iterations 0–199 in the samples;
- the probe's I/O mode and COLLECT_PERF flag are as scheduled, and
  `run_duration` is present on every call when the flag is on (absent when off);
- the probe's `Cpus_allowed` is exactly 4–7 (`main`) or 0–3 (`q2_*`), and every
  call's CPU before and after lies inside it;
- **pin held before and after the invocation:** in both snapshots the NPU and
  DDR `cur_freq`, `min_freq` and `max_freq` equal the cell's levels, and
  `policy4`'s `scaling_cur_freq`, `scaling_min_freq` and `scaling_max_freq`
  equal its A72 level;
- **pin held on every call:** every call's NPU and DDR `cur_freq`, before and
  after, equal the pin; for a `main` invocation every call's CPU frequency
  equals the A72 pin;
- the co-run flag matches the variant.

A cell whose pin does not read back after the settle is not run; its
invocations are logged as manipulation failures (invalid). An invalid
invocation is excluded from every fit and comparison, and reported. A fit
needs **every** registered grid cell valid; a missing cell is reported, never
fitted around.

## Analysis (fixed)

- **Cell value:** the median of the cell's run medians (3 runs per invocation,
  pooled over both passes: 6 runs).
- **Per-call derived phases:** `sync = t_run − run_duration`,
  `data_movement = t_set + t_get`, `total = t_set + t_run + t_get`.
- **Fits:** ordinary least squares on the {{N_GRID}} grid cells, per workload
  and per phase (`run_duration`, `t_run`, `sync`, `t_set`, `t_get`,
  `data_movement`, `total`).
- **Uncertainty:** percentile bootstrap over runs: 2000 replicates, seed 104;
  each replicate resamples each cell's runs with replacement, keeping a run's
  phases together, and refits. 95 % intervals.
- **Interaction test:** the additive model is **rejected** for a workload and
  phase iff the bootstrap CI of d excludes 0 **and** |d| ≥ 5 % of the fitted
  value at the reference. A rejected `run_duration` model is reported as
  "interacting limits" for that workload, and no shares are claimed.
- **Shares at the reference** (only when M1 PASSES and the `run_duration`
  model is not rejected): compute b, memory c and NPU-fixed a from the
  `run_duration` fit, synchronization and data movement as the reference cell's
  values; each divided by their sum. Each share carries its CI. With M2 not
  PASS the memory share is reported with that caveat.
- **Data movement:** normal − zero-copy at the reference and at the low DDR
  extreme, decomposed into `run_duration`, sync and data movement with CIs;
  the zero-copy / normal ratio of `t_set + t_get`; `t_set + t_get` at the low
  DDR extreme over the reference.
- **CPU sensitivity:** A72 1008 / 2208 ratios of sync, data movement, `t_run`
  and total, with CIs.

## Manipulation checks

Each is evaluated per pass on that pass's cell values. **PASS** only if it
holds in both passes; **FAIL** if it fails in either or its evidence is
missing.

- **M1, NPU pin effective:** compute anchor run_duration(300) /
  run_duration(950), at DDR 2736, ≥ **2.5** (ideal 950/300 = 3.17).
  FAIL → compute and memory are reported **inseparable**: no compute or memory
  share for any workload. The only route left is an external profiler or
  per-subsystem power (no sensor exists).
- **M2, DDR pin effective on the NPU side:** memory anchor run_duration(1320)
  / run_duration(2736), at NPU 950, ≥ **1.4** (ideal 2.07). FAIL → memory
  shares carry the caveat that the DDR manipulation was not shown to reach the
  NPU.
- **M3, synchronization invariant:** the sync anchor's `t_run − run_duration`
  varies < **10 %** across all NPU × DDR cells (max / min − 1). FAIL → the
  sync definition picks up clock-dependent work; sync shares carry the caveat.
- **M4, zero-copy removes data movement:** for the data-movement anchor at the
  reference, zero-copy removes ≥ **80 %** of `t_set + t_get`. FAIL → the
  normal − zero-copy difference is not a clean measure of data movement.

{{THRESHOLD_NOTE}}

## Questions

- **Q1 (localizes #41):** ResNet50, NPU 950, DDR 1320 vs 2736: the effect on
  `total`, split into `run_duration`, sync and data movement, each with a CI.
  - **Localization rule:** *no resolved effect* if the CI of Δtotal contains
    0; else *device* if the CI of Δrun_duration / Δtotal lies above 0.5;
    *host* if it lies below 0.5; *split* otherwise.
  - The C probe's Δ is compared with #41's +7.03 / 7.31 ms
    (`RKNNLite.inference`) descriptively only: different call paths.
- **Q2 (secondary, localizes #20):** ResNet50 at the reference cell on CPUs
  0–3, with vs without STREAM on CPUs 4–7: the same decomposition and rule.

## Predictions, each tied to the decision it informs

Drafted before any measured run. A prediction is a hypothesis; its FAIL is a
finding. Verdicts: **PASS** when the CI lies entirely on the predicted side of
the threshold, **FAIL** when it lies entirely on the other, **UNRESOLVED**
when it straddles, **NOT TESTABLE** without valid evidence.

| | Prediction | If it holds → decision | If it fails → decision |
|---|---|---|---|
| P1 | Small models (tiny CNN, KWS) are **host-dominated**: at the reference, (sync + data movement) / total ≥ 0.5, i.e. 1 − run_duration / total. Both must PASS | Fewer, larger calls; batching; keep the host core awake/fast while waiting; zero-copy. A faster NPU or a smaller model is **not** the fix. Sets the per-call floor for streaming KWS at a 40 ms hop | Device time matters even for small models: model-side levers stay in play |
| P2 | Large models (ResNet50, MobileNetV2 fp16) are **device-dominated**: run_duration / total ≥ 0.5 at the reference. Both must PASS | Model-side levers (quantization, pruning, fewer bytes) pay off directly; integration work is secondary | Call-level "NPU latency" figures, ours and vendors', overstate the accelerator share; integration first |
| P3 | ResNet50's `run_duration` has a resolved **memory** component: the CI of c lies above 0 | Concurrent DRAM users (ISP, display, CPU) are a system constraint (#20); `dmc_ondemand`'s ramp is a latency risk (#24/#41). Raising the NPU clock alone wastes power | The DDR level does not reach the device run; #41's effect sits in the host path (Q1) |
| Q1 | (question, no direction registered) | *device* → fix the NPU memory path and DDR policy (pin `dmc` during inference, reduce bytes). *host* → integration fix (zero-copy, or a pinned `dmc` for the copies). Same symptom, opposite remedy | *split* → both remedies, sized by the split. *no resolved effect* → the C call path does not reproduce #41's DDR sensitivity |
| Q2 | (question, no direction registered) | *device* → isolate schedules (hardware contention); *host* → fix the copy path (software) | *split* / *no resolved effect* reported as such |

**Per-workload class (descriptive, not predicted):** for every workload with
shares, the largest share names its class (compute, memory, NPU-fixed,
synchronization or data movement) and, through the #104 implication table,
its lever:

| Dominant share | Lever | Rules out |
|---|---|---|
| compute | quantization, pruning, smaller architectures; NPU DVFS as the latency/energy lever; multi-core split may help | memory clock, zero-copy or runtime overhead as the main lever |
| memory | reduce bytes (int8 weights, fusion, smaller activations); raising the NPU clock wastes power; concurrent DRAM users become a constraint | reading int8's speedup as arithmetic |
| synchronization | fewer, larger calls; batching; keep the host core awake or fast; multi-core split may hurt | a faster NPU or a smaller model as the fix |
| data movement | zero-copy I/O and NPU-native layout/dtype first: an integration fix; couples latency to CPU and DDR policy | judging the accelerator by call wall time |

MobileNetV2 int8 versus fp16 (#38: Python overhead hid int8's speedup) is
reported descriptively: which component int8 shrinks (compute b, memory c or
neither) is read from the two fits, without a registered direction.

## Perturbation control (COLLECT_PERF)

At the reference cell every workload also runs with COLLECT_PERF **off**.
The flag is flagged as **perturbing** a workload iff the bootstrap CI of
t_run(on) / t_run(off) excludes 1 **and** the ratio differs from 1 by more
than 5 %. A perturbed workload's shares are reported with that caveat; the
perf-off `t_run`, `t_set + t_get` and total stand as its uninstrumented
reference.

## Closing rule

**#104 is answered** when:

1. every invocation is valid and all share one boot;
2. M1–M4 each resolve to PASS or FAIL; and
3. every workload ends in one of: shares with CIs; "interacting limits"
   (additive model rejected); or "inseparable" (M1 FAIL).

The analysis reports this as `question_answered`. P1–P3, Q1 and Q2 are
reported with whatever verdict they reach; an UNRESOLVED prediction does not
block closing. If any invocation is invalid, the affected workloads are
reported as not answered, the residual unknown is documented, and a follow-up
issue is filed. Nothing is re-run under this pre-registration.

## Disclosures: what was seen before this file

{{SMOKE_DISCLOSURE}}

## Coverage — NOT measured

- **NPU execution time on the device: NOT measured.** `run_duration` is
  driver-reported; wall phases are host-clock times.
- **The hardware NPU, DDR and CPU clocks: NOT measured.** Only the devfreq /
  cpufreq requested levels are read; M1/M2 test their effect behaviourally.
- **NPU bytes moved, DDR bandwidth: NOT measured.** No DMC PMU is exposed
  (only `armv8_cortex_a53`/`a72` under `/sys/bus/event_source`).
- **Energy and per-subsystem power: NOT measured** (B3 is floor-limited at
  27.3 mW; no rail sensor exists).
- **Thermal state: NOT controlled.** One `soc-thermal` reading before and
  after each invocation, descriptive.
- **Other clock levels** (NPU 400/600/800/900; DDR {{UNPINNED_DDR}}; A72 other than 2208
  and 1008), other core masks, multi-context and multi-core runs: not
  measured.
- **Transfer:** the scope is these models, this board, runtime 2.3.2 and this
  kernel. The method's transfer to other NPUs is a hypothesis until repeated
  there.

