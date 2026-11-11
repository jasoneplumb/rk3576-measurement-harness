# Pre-registration: per-call compute, memory, synchronization and data-movement limits (issue #104)

Merged before any measured run. The rules here are fixed. A result outside a
prediction is a finding, never a cue to adjust the protocol. A failed
invocation is recorded as failed. It is not re-run within this
pre-registration; the only exception is an invocation **cut off by a reboot**
(see *Board stability*). Any other re-run would need a new, merged addendum.

## Question and scope

For each workload on the ROCK 4D (RK3576), how much of one inference call is
limited by:

- **compute:** NPU arithmetic throughput;
- **memory:** NPU-side DRAM bandwidth or latency during execution;
- **synchronization:** submit, completion and wakeup cost per call,
  independent of work size;
- **data movement:** host↔NPU-buffer copy, layout/dtype conversion and cache
  maintenance outside the NPU run?

#41 showed that the DDR level is a causal route into the ResNet50 call (+7.03 /
7.31 ms at 1320 MHz). Its boundary was `RKNNLite.inference` call wall time,
though, so the cost could sit in NPU execution or in the host path. #20 showed
CPU↔NPU interference in both directions; its route is unresolved (knowledge
map, backlog rank 5). No DMC PMU is exposed. The answer here comes from
**manipulating clocks per phase**, not from new counters.

**Claims discipline:**
- Every timing quantity is a host `CLOCK_MONOTONIC_RAW` wall time around a
  single C API call (`t_set`, `t_run`, `t_get`). Every timing invocation runs
  with `RKNN_FLAG_COLLECT_PERF_MASK` **off** (see *Why perf is off*).
- `run_duration` is **driver-reported** (`rknn_query(RKNN_QUERY_PERF_RUN)`,
  µs), read only in the separate perf-on invocations. It is never called
  measured accelerator time, and it enters no fit, share, check or prediction.
- A devfreq `cur_freq` is the **requested** level. The SCMI clock tree showed
  `scmi_clk_npu` at 200 MHz while devfreq read 500 MHz (issue #104,
  feasibility). Whether a pin acts is shown **behaviourally** (M1–M3), never
  assumed from `cur_freq`.
- The C probe is a different call path from `RKNNLite.inference` (#41) and from
  `rknn_benchmark` (#18, #20). Its absolute times are not compared with theirs
  as like for like.
- The anchors' classes (sync, compute, memory, data movement) are
  **hypotheses**. The smoke showed they are not pure. **Anchor purity is an
  outcome to report, not an assumption**; no attribution depends on it.
- Energy, power and thermal state are NOT measured.

## Operational definitions (each is a manipulation, not a label)

Per call, `scripts/rknn_phase_probe.c` (schema `rknn-phase-probe-0.2`)
records:

| Phase | Normal I/O | Zero-copy I/O |
|---|---|---|
| `t_set` | `rknn_inputs_set`: float32 in the model's NHWC input layout, `pass_through = 0`; the runtime converts the dtype | `memcpy` of the pre-converted native-layout input into the `rknn_create_mem` buffer + `rknn_mem_sync(TO_DEVICE)` |
| `t_run` | `rknn_run` wall | `rknn_run` wall |
| `t_get` | `rknn_outputs_get` (`want_float`, preallocated) | `rknn_mem_sync(FROM_DEVICE)` on the native-layout output |

**Normal-I/O input layout.** librknnrt 2.3.2 rejects a float32 NCHW buffer for
an NHWC model input. It logs `unsupported src layout for normalize` and still
returns `RKNN_SUCC`, and the model runs on a stale input (#105, first smoke:
every normal-mode output was wrong). The probe therefore transposes NCHW → NHWC
**once, before the calls**, which is the producer's job, just as the zero-copy
input is pre-converted. `RKNNLite.inference(data_format='nchw')` does the same
transpose inside its Python call.

The fit, per workload and phase, uses cell values over the NPU × DDR grid,
perf off, normal I/O:

  t = a + b·(950 / f_NPU) + c·(2736 / f_DDR)

An interaction model, `t = a + b·x + c·y + d·x·y`, is fitted alongside to test
additivity. The reference point is NPU 950 / DDR 2736 / A72 2208 MHz
(x = y = 1).

| Limit | Defined as | Manipulation that isolates it |
|---|---|---|
| compute | b of the perf-off `t_run` fit | NPU pin 300 / 500 / 700 / 950 MHz at fixed DDR and CPU |
| memory | c of the perf-off `t_run` fit | DDR pin 534 / 1320 / 1968 / 2736 MHz at fixed NPU and CPU |
| synchronization | **the fixed per-call cost:** the intercept a of the perf-off `t_run` fit (it scales with neither clock), with its CI; and the near-empty sync anchor's perf-off `t_run`, with its NPU, DDR and A72 sensitivity | invariance to the NPU and DDR pins; A72 2208 vs 1008 MHz |
| data movement | `t_set + t_get`; normal minus zero-copy | zero-copy mode; A72 and DDR sensitivity |

**Why sync is not `t_run − run_duration`.** In every perf-on smoke cell,
`run_duration` equals `t_run` to within 0.6–4.7 µs: the driver-reported value
behaves like a host-side interval inside librknnrt. So `t_run − run_duration`
is reported only as a diagnostic (`driver_gap`). The intercept a can include
work on a clock domain that neither pin moves; the sync anchor's sensitivities
bound how much of it is NPU- or A72-clocked.

**Why perf is off.** COLLECT_PERF multiplies `t_run` at the reference
(post-fix smoke, NOT DATA):

| Workload | Perf on / perf off |
|---|---|
| sync anchor | 6.3× (185.9 / 29.6 µs) |
| KWS | 6.7× |
| tiny CNN | 5.5× |
| MobileNetV2 fp16 | 2.2× |
| compute anchor | 1.33× |
| ResNet50 | 1.23× (26.41 / 21.46 ms) |

Instrumenting the run changes it, so no timing cell is instrumented.

## Device under test (fixed for all invocations)

- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12 vendor image, kernel
  `6.1.84-13-rk2410-nocsf`. Every invocation records
  `/proc/sys/kernel/random/boot_id` in its provenance and in both clock
  snapshots.
- **Clock domains:**
  - NPU devfreq `27700000.npu`, `rknpu_ondemand`, 300–950 MHz (8 levels).
  - DDR devfreq `dmc`, `dmc_ondemand`: 534 / 1320 / 1968 / 2736 MHz.
  - A72 `policy4` (CPUs 4–7), `ondemand`, maximum 2208 MHz.
  - A53 `policy0` (CPUs 0–3): untouched, recorded.
- **Pinning:** per clock cell, `min_freq = max_freq` on the NPU and `dmc`
  devfreq, and `scaling_min_freq = scaling_max_freq` on `policy4`.
  - No governor is changed; min = max leaves each one a single choice.
  - Writes go through `sudo -n tee` to exactly those six files.
  - The originals are saved before the first write and restored on every exit
    path (success, failure or signal) by a trap, which prints the restored
    state.
- **Shared board.** The board is shared with `commonground-device-bringup`
  (users `cg-ground` / `cg-run`). That project's users and files are never
  touched.
  - `run-all`, `resume` and `run-all-inner` **refuse to start** while
    `pgrep -af 'cg_|cg-ground|cg-run'` matches. Kernel threads (`PID [name]`)
    are excluded, because the board's `[blkcg_punt_bio]` always matches `cg_`.
  - Both clock snapshots of every invocation record the match list.
- **Background:** the user audio units are stopped for the session
  (`scripts/kws_stage6_board.sh audio-stop`) and restored afterwards, as #24.
  The run is unattended (`scripts/limits_board.sh run-all`, detached). Nobody
  connects to the board between the start and the computed end time; a
  progress check is host-side only (ping). The one exception is a `resume`
  after a power loss (see *Board stability*).
- **Power-key fault:** the board has spurious `rk805 pwrkey` (RK806 PWRON)
  events, and logind can turn one into an orderly power-off (#105, 2026-11-10:
  four power-offs in ~80 min). Before the start the operator records
  `uptime` and `journalctl -b 0 | grep -ci "power key"`. logind's
  configuration is **not** changed for this session.

## Software and artifacts (fixed)

- **Code:** the session runs at the merge commit of this file, or a later
  commit that changes no registered rule. It runs from a detached checkout
  synced by git bundle, with a clean tracked tree.
  - Every invocation records `git_commit`, `git_dirty` and this file's blob
    (`preregistration_blob`).
  - `run-all` refuses to start unless this file is committed in the checkout.
- **Probe:** `artifacts/rknn_phase_probe`, built on the board by
  `scripts/limits_board.sh build` (`scripts/build_rknn_phase_probe.sh`, gcc
  12.2.0, `-std=gnu11 -O2 -Wall -Wextra -Werror`, linked against
  `/usr/lib/librknnrt.so`).
  - Its provenance records the source, header, binary and library SHA256.
  - Source at the smoke: `4673f948…4dfc56`.
  - Every invocation records the probe's SHA256; all must be equal.
- **Runtime:** librknnrt 2.3.2 at `/usr/lib/librknnrt.so`, SHA256
  `d31fc19c…738e8`. Requested NPU core mask 0 (`rknn_set_core_mask`).
- **STREAM (Q2):** `artifacts/stream`, STREAM 5.10 as #20, SHA256
  `979f39a2…4b48`.
- **Per invocation:** 30 warm-up + 200 measured calls × 3 runs, one process,
  one context (project defaults). The two passes are the independent repeat.

### Workloads

Every model, input and reference SHA256 is recorded per invocation. The
values below were read in the post-fix smoke.

| Name | Model (`artifacts/`) | SHA256 | Input attr (NHWC) | Check |
|---|---|---|---|---|
| sync | `limits_sync_rk3576.rknn`: Add on 8 elements | `ed601c67…23408` | 1×1×1×8 | atol 0.002 (simulator-scaled, fp16 floor) |
| compute | `limits_compute_rk3576.rknn`: 8 × 3×3 conv, 256 ch @ 14×14 | `0ecdbc33…59923` | 1×14×14×256 | atol 0.02 |
| memory | `limits_memory_rk3576.rknn`: 12 × 1×1 conv, 16 ch @ 256×256 | `984878f9…ee765` | 1×256×256×16 | atol 0.004 |
| datamove | `limits_datamove_rk3576.rknn`: one Add on 1×8×512×512 | `b019f5e7…a9bb6` | 1×512×512×8 | atol 0.003 |
| tiny_cnn | `small_cnn_rk3576.rknn` | `327a5216…489d3` | 1×32×32×3 | atol 2e-3, rtol 0.05 (harness default) |
| kws | `kws_logits_rk3576.rknn` | `d8f1bd2e…f2249` | 1×49×10×1 | atol 0.05 (#27) |
| mnv2_fp16 | `mobilenetv2_rk3576.rknn` | `36af7838…d72b2` | 1×224×224×3 | atol 0.1 (#38) |
| mnv2_i8 | `mobilenetv2_i8_rk3576.rknn` | `a943fa37…f71ac` | 1×224×224×3 | reference top-1 only (#38: no derived int8 tolerance) |
| resnet50 | `resnet50_rk3576.rknn` | `0f754bf5…df120` | 1×224×224×3 | atol 0.06 (#17) |

The anchors are generated deterministically by `make limits-anchors`
(`scripts/make_limits_anchors.py`). Models are never committed.

## Grid and invocations

A **clock cell** is one (NPU, DDR, A72) pin. Inside a cell, every invocation
runs back to back after one pin and one 10 s settle. Each cell's pin is read
back from `cur_freq` before its first invocation; a cell that does not hold
is not run.

| Cells | Invocations per cell |
|---|---|
| NPU {300, 500, 700, 950} × DDR {534, 1320, 1968, 2736} at A72 2208 (16 cells) | every workload: normal I/O, perf **off**, submitter on CPUs 4–7 |
| reference cell 950 / 2736 / 2208 (one of the 16) | additionally: every workload in **zero-copy** (perf off); every workload with perf **on** (the driver diagnostic: perturbed, enters no fit); ResNet50 on CPUs 0–3 alone (`q2_alone`) and with STREAM on CPUs 4–7 (`q2_corun`), perf off |
| 950 / 534 / 2208 (the low DDR extreme) | additionally: every workload in zero-copy (perf off) |
| 950 / 2736 / **1008** | every workload: normal I/O, perf off, CPUs 4–7 |

That is 17 cells and **182 invocations per pass, 364 in all**.

- **Correctness preflight (not data):** before the schedule, and again after
  any resume, the reference cell is pinned and every workload runs in normal
  and zero-copy I/O for 2 warm-up + 5 calls. If **any** output fails its check,
  the measured run is **refused**, and the clocks are restored.
- **Q2's co-run** repeats #20's placement:
  - the probe runs on the A53 cluster (CPUs 0–3);
  - the unmodified STREAM binary runs back to back on CPUs 4–7 with
    `OMP_NUM_THREADS=4`, `OMP_PROC_BIND=close` and `OMP_PLACES=cores`;
  - STREAM starts 3 s before the probe and stops after it.
- **Order:** `scripts/limits_analyze.py schedule --seed 104`. Each pass shuffles
  the cell order, then each cell's invocations, with
  `random.Random(104 * 10 + pass)`.
- **Estimated duration:** about **1 h 15 min** of board time (73–78 min).
  - Basis:
    - the post-fix smoke's per-call medians at the reference;
    - the anchors' NPU 300 (2.28×) and DDR 534 (2.81×) `t_run` slowdowns,
      applied to `t_run` additively (73 min) or multiplicatively (78 min);
    - A72 1008 doubling `t_set + t_get` (1.98×);
    - 690 calls per invocation, 1.2 s overhead per invocation (smoke), and a
      10 s settle per cell.
  - Register a **2 h** unattended window, including audio-stop, the preflight
    and the restore. The first host-side completion check is at start + 90 min.

## Measurands

- **Per call:**
  - `t_set`, `t_copy` (zero-copy), `t_run` and `t_get`, in µs on
    `CLOCK_MONOTONIC_RAW`;
  - `run_duration` (driver-reported, perf-on invocations only);
  - the calling CPU, its `scaling_cur_freq`, and the NPU and DDR `cur_freq`,
    read just before and just after the call, outside it;
  - the output check (element count, finiteness, tolerance or top-1).
- **Per invocation:**
  - the probe's `meta.json`: runtime and driver versions, normal and native
    tensor attributes, the normal-I/O host layout, flags, affinity, clock
    resolution;
  - `clocks_pre.json` / `clocks_post.json`: governor, min, max and cur of all
    three pinned domains, the A53 policy, `soc-thermal`, the boot id and the
    foreign-process match list;
  - `provenance.json`: SHA256 of model, input, reference, probe and library;
    git state; this file's blob; boot id; co-run flag.

## Validity rules (implemented in `scripts/limits_analyze.py`)

An invocation is **valid** only if all of these hold:

- **reference correctness:** every output passes its check, and `meta.json`
  says so;
- the tracked tree is clean, and this file is committed (its blob is recorded);
- the protocol is 30 / 200 / 3, and the samples hold exactly runs 0–2 ×
  iterations 0–199;
- the probe's I/O mode and perf flag are as scheduled; `run_duration` is
  present on every call when the flag is on and absent when it is off;
- the probe's `Cpus_allowed` is exactly 4–7 (`main`) or 0–3 (`q2_*`), and every
  call's CPU, before and after, lies inside it;
- **pin held before and after the invocation:** in both snapshots, the NPU and
  DDR `cur_freq`, `min_freq` and `max_freq` equal the cell's levels, and
  `policy4`'s `scaling_cur_freq`, `scaling_min_freq` and `scaling_max_freq`
  equal its A72 level;
- **pin held on every call:** every call's NPU and DDR `cur_freq`, before and
  after, equal the pin; for a `main` invocation, every call's CPU frequency
  also equals the A72 pin;
- the co-run flag matches the variant;
- **board stability:** the provenance and both snapshots carry one and the same
  boot id (`single_boot_invocation`). **An invocation spanning a boot is
  void.**
- **shared board:** both snapshots record an empty foreign-process list
  (`no_foreign_processes`).

An invalid invocation is excluded from every fit and comparison, and
reported. A fit needs **every** registered grid cell valid; a missing cell is
reported, never fitted around.

### Board stability: the session is resumable

If the board powers off or reboots during the session:

1. Every invocation that ended before the boot keeps its result, whether ok or
   FAILED; a failed invocation is never re-run.
2. The invocation in progress has no `INV_END`. It is **void**: its directory
   moves to `void/`, and it runs again on resume.
3. After the board is back, the operator records `uptime` and the power-key
   count, then runs `scripts/limits_board.sh resume`. That command:
   - refuses if a foreign process runs or the run is alive;
   - re-runs the correctness preflight on the new boot;
   - continues **the registered schedule as first written** (never
     regenerated) from the first invocation without an `INV_END`, re-pinning
     and settling that cell first.
4. Pins reset at boot, and the trap's restore runs on the next exit.
5. **Resume cap (operator-procedural; no code gate).** The operator resumes
   a session **at most three times**. After a fourth power loss the session
   ends, and what is missing is reported, not collected. The tooling does not
   refuse a fourth `resume`. Every resume writes a `RESUME … boot <id>` line
   to `progress.log`, and the analysis reports the boot count. The results
   doc must state both. A session with more than four boots, or more than
   three `RESUME` lines, breaks this rule: it is reported as such, and its
   invocations after the third resume are excluded by the results author.

The analysis pools valid invocations across boots. It reports the boot
count, and for every cell, the boot in which it ran.

## Analysis (fixed)

- **Cell value:** the median of the cell's run medians (3 runs per invocation,
  pooled over both passes: 6 runs).
- **Per-call derived phases:**
  - `data_movement = t_set + t_get`;
  - `total = t_set + t_run + t_get`;
  - perf-on only: `driver_gap = t_run − run_duration`.
- **Fits:** ordinary least squares on the 16 grid cells (perf off, normal I/O),
  per workload, for `t_run`, `t_set`, `t_get`, `data_movement` and `total`.
- **Uncertainty:** percentile bootstrap over runs, 2000 replicates, seed 104.
  Each replicate resamples each cell's runs with replacement, keeping a run's
  phases together, and refits. All intervals are 95 %.
- **Interaction test:** the additive model is **rejected** for a workload and
  phase iff the bootstrap CI of d excludes 0 **and** |d| ≥ 5 % of the fitted
  value at the reference. A rejected `t_run` model is reported as
  "interacting limits" for that workload, and no shares are claimed.
- **Shares at the reference:** computed only when M1 PASSES and the `t_run`
  model is not rejected.
  - Components: compute b, memory c and synchronization a (from the `t_run`
    fit), and data movement (the reference cell's `t_set + t_get`).
  - Each component is divided by their sum, and each share carries its CI.
  - The modelled total is reported next to the observed reference total.
  - If M2 does not PASS, the memory share is reported with that caveat.
- **Synchronization section:**
  - the sync anchor's reference `t_run` with its CI;
  - its NPU 300 / 950, DDR 534 / 2736 and A72 1008 / 2208 ratios;
  - every workload's intercept a with its CI.
- **Anchor purity (outcome):** for each anchor, the ratios of `t_run` and
  `t_set + t_get` under NPU 300, DDR 534 and A72 1008, and zero-copy / normal,
  each against the reference, with CIs.
- **Data movement:** normal − zero-copy at the reference and at DDR 534,
  decomposed into `t_run`, `t_set` and `t_get` with CIs.
- **Driver diagnostic (perf-on, perturbed):** per workload, `run_duration`,
  `driver_gap` and t_run(perf on) / t_run(perf off).
  - The flag is marked as **perturbing** a workload iff the CI of the ratio
    excludes 1 **and** the ratio differs from 1 by more than 5 %.
  - Descriptive only.

## Manipulation checks: does each manipulation act?

Each check is evaluated per pass, on that pass's perf-off cell values. It
**PASSES** only if it holds in both passes. It **FAILS** if it fails in
either pass or its evidence is missing.

**Threshold rule:** each threshold is **half the post-fix smoke effect,
rounded down to 0.05**. For a ratio r, the threshold is
1 + ⌊(r − 1)/2⌋₀.₀₅; for a removed fraction f, it is ⌊f/2⌋₀.₀₅. Half the
effect still demands a clear effect in the stated direction. It also leaves
room for the smoke's one 20-call median per cell to have overstated the
effect; the smoke gives no estimate of run-to-run spread. The first smoke's
drafted thresholds (2.5 / 1.4 / 10 %
/ 80 %) are withdrawn. They were set before any perf-off number existed, and
the first smoke's normal I/O was broken.

| Check | Measure (perf off) | Smoke | Threshold | Ideal | FAIL means |
|---|---|---|---|---|---|
| **M1** NPU pin acts | compute anchor `t_run`(NPU 300) / `t_run`(950), DDR 2736 | 2.28 | **≥ 1.60** | 3.17 | compute and memory are **inseparable**: no compute or memory share for any workload. The only route left is an external vendor profiler or per-subsystem power (no sensor exists) |
| **M2** DDR pin acts on the NPU side | memory anchor `t_run`(DDR 534) / `t_run`(2736), NPU 950 | 2.81 | **≥ 1.90** | 5.12 | memory shares carry the caveat that the DDR manipulation was not shown to reach the NPU |
| **M3** A72 pin acts on the host side | datamove anchor `t_set + t_get`, A72 1008 / 2208 | 1.98 | **≥ 1.45** | 2.19 | the A72 1008 ratios (sync and data movement CPU sensitivity) are not interpretable |
| **M4** zero-copy removes data movement | datamove anchor, 1 − (`t_set + t_get`)zero-copy / (`t_set + t_get`)normal, reference | 0.956 | **≥ 0.45** | 1 | normal − zero-copy is not a clean measure of data movement |

## Questions

- **Q1 (localizes #41):** ResNet50, NPU 950, DDR 1320 vs 2736. The effect on
  `total` is split into `t_run` and `t_set + t_get`, each with a CI.
  - **Localization rule:**
    - *no resolved effect* if the CI of Δtotal contains 0;
    - else *run* if the CI of Δt_run / Δtotal lies above 0.5;
    - *data movement* if it lies below 0.5;
    - *split* otherwise.
  - The C probe's Δ is compared with #41's +7.03 / 7.31 ms
    (`RKNNLite.inference`) descriptively only, because the call paths differ.
- **Q2 (secondary, localizes #20):** ResNet50 at the reference cell on CPUs
  0–3, with vs without STREAM on CPUs 4–7. It uses the same decomposition and
  rule.

## Predictions, each tied to a row of #104's decision table

The rows are from the [decision linkage comment](https://github.com/jasoneplumb/rk3576-measurement-harness/issues/104#issuecomment-6775804749).
A prediction is a hypothesis; its FAIL is a finding. Verdicts:
- **PASS** when the CI lies entirely on the predicted side of the threshold;
- **FAIL** when it lies entirely on the other side;
- **UNRESOLVED** when it straddles;
- **NOT TESTABLE** without shares (M1 not PASS, an incomplete grid, or
  interacting limits).

| | Prediction | Decision-table row | If it holds → decision | If it fails → decision |
|---|---|---|---|---|
| P1 | Small models (tiny CNN, KWS) are dominated by fixed and host-side cost: (sync a + data movement) / modelled total ≥ 0.5 at the reference. Both must PASS | **synchronization** and **data movement** | Fewer, larger calls; batching; keep the host core awake/fast while waiting; zero-copy. A faster NPU or a smaller model is **not** the fix. Sets the per-call floor for streaming KWS at a 40 ms hop | Clock-scaled NPU work matters even for small models: model-side levers stay in play |
| P2 | Large models (ResNet50, MobileNetV2 fp16) are dominated by clock-scaled NPU work: (compute b + memory c) / modelled total ≥ 0.5 at the reference. Both must PASS | **compute** and **memory** | Model-side levers (quantization, pruning, fewer bytes) pay off directly; integration work is secondary | Call-level "NPU latency" figures, ours and vendors', overstate the accelerator share; integration first |
| P3 | ResNet50's perf-off `t_run` has a resolved **memory** component: the CI of c lies above 0 | **memory** | Concurrent DRAM users (ISP, display, CPU) are a system constraint (#20); `dmc_ondemand`'s ramp is a latency risk (#24/#41). Raising the NPU clock alone wastes power | The DDR level does not reach the device run; #41's effect sits in the host path (Q1) |
| Q1 | (question, no direction registered) | **memory** vs **data movement** (#41) | *run* → fix the NPU memory path and DDR policy (pin `dmc` during inference, reduce bytes). *data movement* → integration fix (zero-copy, or a pinned `dmc` for the copies). Same symptom, opposite remedy | *split* → both remedies, sized by the split. *no resolved effect* → the C call path does not reproduce #41's DDR sensitivity |
| Q2 | (question, no direction registered) | #20's route | *run* → isolate schedules (hardware contention); *data movement* → fix the copy path (software) | *split* / *no resolved effect* reported as such |

**Per-workload class (descriptive, not predicted):** for every workload with
shares, the largest share names its class, and through the decision table,
its lever:

| Dominant share | Lever | Rules out |
|---|---|---|
| compute (b) | quantization, pruning, smaller architectures; NPU DVFS as the latency/energy lever; a multi-core split may help | memory clock, zero-copy or runtime overhead as the main lever |
| memory (c) | reduce bytes (int8 weights, fusion, smaller activations); raising the NPU clock wastes power; concurrent DRAM users become a constraint | reading int8's speedup as arithmetic |
| synchronization (a) | fewer, larger calls; batching; keep the host core awake or fast; a multi-core split may hurt | a faster NPU or a smaller model as the fix |
| data movement (`t_set + t_get`) | zero-copy I/O and NPU-native layout/dtype first: an integration fix; couples latency to CPU and DDR policy | judging the accelerator by call wall time |

**Read descriptively, without a registered direction:**
- MobileNetV2 int8 vs fp16 (#38: Python overhead hid int8's speedup): which
  component int8 shrinks (b, c, a or `t_set + t_get`) is read from the two
  fits.
- #38's ~5.5 ms Python overhead and #60's batching (≤ 38 mW) are read against
  the a and `t_set + t_get` components.

## Closing rule

**#104 is answered** when:

1. every invocation in the schedule is valid (void invocations re-run on
   resume count by their re-run);
2. M1–M4 each resolve to PASS or FAIL; and
3. every workload ends in one of three states:
   - shares with CIs;
   - "interacting limits" (additive `t_run` model rejected);
   - "inseparable" (M1 FAIL).

The analysis reports this as `question_answered`, with the boot count. P1–P3,
Q1 and Q2 are reported with whatever verdict they reach; an UNRESOLVED
prediction does not block closing.

If any invocation is invalid, the affected workloads are reported as not
answered, the residual unknown is documented, and a follow-up issue is filed.
Nothing is re-run under this pre-registration except a void, cut-off
invocation on resume.

## Disclosures: what was seen before this file

- **The first board smoke** (#105, 2026-11-11T04:45Z, `7a1968d`, NOT DATA; 5 +
  20 calls, one repeat, perf **on**): every normal-mode output was wrong (the
  layout bug above). It gave the perf-on anchor ratios 2.23 (compute, NPU) and
  1.18 / 2.84 (memory, DDR 1320 / 534), and `run_duration ≈ t_run`. These
  findings produced this protocol's perf-off timing, its sync definition and
  DDR 534 in the grid.
- **The post-fix smoke** (#105, 2026-11-11T05:00Z, `483d599`, NOT DATA; 5 + 20
  calls, one repeat):
  - 40/40 invocations correct;
  - every reference-cell median of every workload: normal and zero-copy perf
    off, and perf on;
  - the anchors at NPU 300, DDR 534 and A72 1008;
  - the memory anchor at DDR 1320.

  **Every M threshold is derived from it.** It also shows that, at the
  reference, the tiny CNN's and KWS's `t_run` (65.5 / 122.6 µs) are of the
  order of the sync anchor's (29.6 µs) plus their `t_set + t_get` (60.7 / 35.1
  µs). That makes P1 plausible before the session. P1 and P2 were drafted
  before either smoke, in #104's decision table and the draft of this file
  (`f6a30c4`), and are kept unchanged in direction.
- **Anchor purity seen in the smoke** (`t_run` ratio vs the reference):

  | Anchor | NPU 300 | DDR 534 | A72 1008 |
  |---|---|---|---|
  | sync | 2.44 | 1.04 | 1.88 |
  | compute | 2.28 | 1.38 | 1.05 |
  | memory | 2.15 | 2.81 | 1.05 |
  | datamove | 1.33 | 2.26 | 1.60 |

  This is why purity is an outcome here.
- **Board state:** spurious power-key power-offs on 2026-11-10 (#105). The
  board is shared with `commonground-device-bringup` (operator note on #105).
- **Not seen:** any 200 × 3 invocation, any grid fit, any interior grid cell
  (NPU 500/700, DDR 1968), and Q1 / Q2.

## Coverage — NOT measured

- **NPU execution time on the device: NOT measured.** `run_duration` is
  driver-reported, and only from perturbed perf-on invocations; wall phases
  are host-clock times.
- **The hardware NPU, DDR and CPU clocks: NOT measured.** Only the devfreq /
  cpufreq requested levels are read; M1–M3 test their effect behaviourally.
- **NPU bytes moved, DDR bandwidth: NOT measured.** No DMC PMU is exposed (only
  `armv8_cortex_a53`/`a72` under `/sys/bus/event_source`).
- **Energy and per-subsystem power: NOT measured.** B3 is floor-limited at
  27.3 mW, and no rail sensor exists.
- **Thermal state: NOT controlled.** One `soc-thermal` reading before and after
  each invocation, descriptive.
- **Uninstrumented driver-side split of `t_run`: NOT measured.** With perf off
  there is no driver-reported quantity; with perf on, the call is perturbed.
- **Other clock levels** (NPU 400/600/800/900; A72 other than 2208 and 1008),
  other core masks, multi-context and multi-core runs, batch sizes above 1,
  and the Python call path: not measured.
- **Transfer:** the scope is these models, this board, runtime 2.3.2 and this
  kernel. The method's transfer to other NPUs is a hypothesis until it is
  repeated there.
