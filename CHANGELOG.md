# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.13.0] - 2026-11-14

The consolidated board baseline, and the method work behind it.
- **Baseline:** one session on one boot reports MobileNetV2 fp16 and int8
  latency, throughput, whole-device power, energy per inference, top-1
  accuracy and software versions under one committed configuration file
  (#107). All six windows valid; P1–P7 PASS.
- **Method:** summaries now carry p90/p99 and a percentile basis (schema 1.4,
  #99) and the process's peak memory footprint (schema 1.5, #100).
- **Engine:** RKNNLite `async_mode` is shown to be a no-op on this runtime, so
  the non-blocking capability stays rejected for RKNN (#21).
- **Registered, not yet run:** the per-call limits experiment (#104) has its
  tooling and pre-registration; its board session has not run.

### Added
- **Consolidated ROCK 4D baseline (#107, PRs #108–#110).** Results in
  `docs/results-rock4d-baseline.md`, machine-readable summary in
  `docs/baseline/rock4d-baseline-summary.json`, protocol in
  `docs/preregistration-rock4d-baseline.md`. fp16: 10.02 ms median call,
  93.7 inferences/s, 3.705 W, 39.6 mJ per inference whole-device and
  15.9 ± 0.6 mJ above idle, 53.1 % top-1. int8: 8.98 ms, 105.4 /s, 3.604 W,
  34.2 mJ and 13.2 ± 0.5 mJ, 52.5 %. Idle 2.212 W; `u_repeat` 55.9 mW.
  Latency is synchronous call wall time; power is boundary 3. The raw
  evidence is attached to this release as `rock4d-baseline-107.tgz`; its
  per-file digests are in `docs/baseline/rock4d-baseline-evidence.sha256`.
- `configs/baseline-rock4d.json`, the executable benchmark configuration, with
  `scripts/baseline_board.sh`, `scripts/baseline_load.py`,
  `scripts/baseline_session.sh`, `scripts/baseline_analyze.py`, and
  `make baseline-session` / `make baseline-analyze`. A load arm timestamps
  every call on the board, so a power window holds an exact inference count
  and needs no ssh.
- Per-stage **p90 and p99** and a `percentile_basis` block in every benchmark
  summary, plus `make bench-1024` for MLPerf-SingleStream-sized runs, which
  are not MLPerf results (schema 1.4, #99, PR #102).
- **Peak memory footprint** per run: process VmHWM read once after the
  measured loop, with model size; NPU/DMA/CMA buffers stay NOT measured
  (schema 1.5, #100, PR #103).
- **Per-call limits experiment, tooling and registration only** (#104, PRs
  #105–#106): `rknn_phase_probe`, four anchor models
  (`make limits-anchors`), `scripts/limits_board.sh`,
  `scripts/limits_analyze.py`, and `docs/preregistration-limits.md`. The
  smoke found that librknnrt 2.3.2 returns success on an NCHW float32 buffer
  for an NHWC model without consuming it, and that `COLLECT_PERF` inflates
  `rknn_run`; the probe transposes once and times with the flag off.
- RKNN `async_mode` semantics probe (`scripts/rknn_async_probe.py`, #21, PRs
  #93–#95) and its result, `docs/results-rknn-async-mode.md`: the flag
  reaches `rknn_init` but `rknn_run` always blocks.
- `docs/knowledge-map.md`: what the committed reports establish, what they do
  not, and a ranked uncertainty-reduction backlog (#96, PR #97).

### Fixed
- The `async_mode` probe attributes outputs bit-exactly and parses both frame
  ids (#21, PR #94).

## [0.12.0] - 2026-11-04

One measurement question closed, one schema frozen, and the streaming
pipeline made observable.
- **Method:** the session drift that bounds every cross-window power
  comparison (#67) is closed as **irreducible at boundary 3 with this
  instrument** — after three registered sessions it survives pinning the A72
  governor and pinning both CPU clusters, and no regulator or USB power state
  the board exposes tracks it. The **27.3 mW floor stands**.
- **Engine:** non-blocking submission (ORT `run_async`) completes #15's
  checklist, and the **clock-namespace metadata is now frozen schema** as of
  `multicontext-0.5`.
- **Observability:** the wake-word pipeline's evidence exports as
  OpenTelemetry traces that reconstruct **16,568 of 16,568** board windows
  exactly (#3, Stage 8).

### Added
- #67 session-drift investigation, three pre-registered board sessions, each
  with its analyzer and tooling committed before any window:
  - **Blocked drift session** (`docs/preregistration-drift.md`, PRs #69–#74):
    a correlation study over #60's evidence, then 24 windows in A/B/B/A
    blocks with instrumented marks. Blocking does **not** lower the floor
    (measured floor 120.6 mW); the drift is concentrated in the continuous
    arm A0; the A72 governor is nominated.
  - **Governor-pin session** (`docs/preregistration-governor-pin.md`, PRs
    #75–#78): A0 under `ondemand` vs `performance`. **`not_supported`** — the
    pinned arm still wandered up to 154.8 mW; the governor is eliminated as
    the sole source.
  - **Power-path session** (`docs/preregistration-power-path.md`, PRs
    #82–#85): both CPU policies pinned, the mark extended with every
    regulator and USB runtime-PM counter. **`none_nominated`** — all 43
    power-path covariates were constant across A0's windows while A0 spanned
    216 mW.
  - `scripts/cpu_pin_board.sh` pins both cpufreq policies and restores each
    governor **and its ondemand tunables**; `scripts/power_path_mark.py`
    extends the instrumented mark; `--nonblocking`, `GOV_CMD` and `PIN_CMD`
    hooks in the session driver.
- Non-blocking engine submission (#48, PR #87): `multicontext_experiment.py
  --nonblocking` (ORT `run_async`; RKNN refused, #21), four engine-namespace
  boundaries per request, schema `multicontext-0.5`. Promotion re-evaluated
  under pre-registration (`docs/preregistration-nonblocking-promotion.md`,
  #88; results `docs/results-nonblocking-promotion.md`, #89): all four items
  pass over twelve run directories.
- Stage 8 OpenTelemetry export (#3, PRs #90–#92): `live_eval.py` records
  exact stage instants and a declared monotonic→epoch offset;
  `scripts/otel_export.py` writes OTLP/JSON traces and verifies exact
  reconstruction (`docs/results-kws-stage8-otel.md`).
- `package_evidence` accepts a source root, unverified directories and extra
  files (#79, PR #80).

### Changed
- **Clock-namespace metadata is frozen schema** as of `multicontext-0.5`
  (`docs/design-engine-interface.md`); changing the `clocks` block's form
  now needs a schema version bump.
- **Dependency:** `opentelemetry-proto==1.27.0` (the newest release that
  accepts the pinned `protobuf==4.25.4`). The container image was rebuilt;
  the previous image is kept as `rkbase:pre-otel-ecd5df33` because earlier
  results cite its ID.
- `docs/design-wake-word-slice.md`: roadmap row 8 is done; Stage 7 and
  boundaries 1–2 remain, both hardware-gated.

### Fixed
- ALSA cards are addressed by card ID, never by number (#81, PR #86): the
  board renumbered its cards, so `hw:1,0` opened HDMI. A regression test
  guards against numeric card references.
- The governor-pin session showed that writing `scaling_governor` resets
  `ondemand`'s tunables and that a name-only restore leaves kernel defaults
  behind; `cpu_pin_board.sh` restores the tunables, verified on the board.

## [0.11.0] - 2026-10-31

Three pre-registered board experiments answered, and a method correction that
changes how every future power comparison must be read.
- **Workloads:** MobileNetV2 joins the suite as a real classification
  workload — board fp16 reproduces the host fp32 reference exactly in
  accuracy, while int8 costs no resolvable top-1 accuracy yet changes one
  prediction in seven.
- **Placement:** #17's slow thread-mode repeats are attributed to EAS putting
  a context's host work on an A53 — 12 of 12 repeats classified correctly.
- **Energy:** the duty-cycling energy trade-off Stage 6 had to defer is now
  measured. Batching saves at most 38 mW of whole-device power, ~13% of what
  the pipeline itself costs.
- **Method, and the most portable result here:** the limiting term on a
  power *difference* between windows is **session repeatability, not the
  instrument**. v0.10.0's 0.017% is a per-window budget; a cross-window
  difference is bounded by ~27 mW, eight times larger.

### Added
- MobileNetV2 workload (#38, PRs #62/#63), pre-registered
  (`docs/preregistration-mobilenetv2.md`, merged before any measured run).
  - `scripts/prepare_mobilenetv2.py`, `scripts/mobilenetv2_corpus.py`: the
    SHA256-pinned zoo model and the ImageNetV2 matched-frequency corpus
    (revision and archive digest pinned), with a golden-contract check.
  - Results (`docs/results-mobilenetv2.md`): board fp16 **531/1000 = host
    fp32's 531/1000**, 99.6% top-1 agreement, and **zero** flips in either
    direction — every disagreement was an image both arms got wrong. int8
    525/1000, 85.4% agreement, exact McNemar **p = 0.48**, so no resolvable
    accuracy cost despite 14.6% of predictions changing. int8's runtime call
    is **1.67× faster**.
  - P1 **FAILS for int8** as a specification error, disclosed: the golden
    tolerance was derived from the *fp16* simulator's deviation and cannot
    bound int8, which the contract document already said. P4 also FAILS —
    int8 was predicted to be the worse arm and is not resolvably worse.
  - **Measure int8's speedup with the vendor control:** Python call overhead
    hides it.
- Placement attribution for #17's thread-mode ceiling (#44, PR #61),
  pre-registered (`docs/preregistration-multicontext-placement.md`).
  - Results (`docs/results-multicontext-placement.md`): **12/12** arm-3
    repeats classified correctly — every slow repeat A53-attributed, every
    fast one not (P1, P3 PASS).
  - **P2 FAILS for missing evidence**, as registered: thread mode produced
    **zero** clean arm-3 repeats in either pass, so the residual interpreter
    effect has no unpinned baseline to measure against. It is not measurable
    unpinned.
- Duty-cycled whole-device energy (#60, PRs #64/#65), pre-registered
  (`docs/preregistration-kws-stage6-energy.md`, merged before any measured
  window). This closes the gap Stage 6 left open for want of an instrument
  and v0.10.0's energy coverage named explicitly.
  - `scripts/fnb58_stage6_energy_analyze.py` **imports** v0.10.0's analyzer
    rather than restating it, so the gap rule, integration, offset
    resolution, rail statistic and per-window budget are reused unchanged.
    New and registered: 600 s window bounds, a `CLOCK_MONOTONIC` bracketing
    check, per-arm aggregation, the repeatability floor, and P1–P7.
  - `scripts/kws_stage6_energy_board.sh` runs Stage 6's unchanged arm entry
    point one arm at a time, detached, so each window records its own
    residency delta over the same interval as its power.
  - `scripts/fnb58_stage6_session.sh` scripts the whole mark sequence: every
    end mark landed 0.40–0.55 s late, against 201 s hand-issued in v0.10.0.
  - Results (`docs/results-kws-stage6-energy.md`): twelve valid 600 s
    windows, six arms × two passes, one boot, one continuous 10,034.7 s
    capture, 0 CRC-bad packets in 250,880, no wedge, no power loss. Batching
    changes whole-device average power by **at most 0.0383 W**; only the 1 s
    ALSA-period arm resolves (3.2696 ± 0.0018 W against the unbatched
    3.3079 ± 0.0017 W). The pipeline's own cost is **+0.2878 W, resolved**.
  - **P6 and P7 FAIL as findings.** P6's ordering inversion is 9.6 mW,
    **2.8× below the resolution floor**, so the prediction was stronger than
    the design could test (follow-up #66). P7 fails because Stage 6's P8 is
    short by 0.0031 in one pass — anticipated in the pre-registration, which
    fixed the consequence in advance: no power figure is invalidated and the
    claim narrows to "the regimes as measured in this session".
  - Batching **reshapes the power distribution far more than the mean**: the
    1 s arms drop the median ~80 mW while raising p95 ~440 mW, with 1.0–2.4%
    of samples above 4.0 W against the unbatched 0.16%.

### Changed
- **How a boundary-3 uncertainty figure may be read.** v0.10.0 reported
  0.0150–0.0177% per window and that remains correct, but #60 establishes it
  is **not** the resolution of a difference between two windows. At 600 s the
  summed budget on a cross-arm difference is 3.2–3.4 mW while measured
  same-arm pass-to-pass agreement is **1.7–27.3 mW**. The registered floor is
  now `max(u_a + u_b, u_repeat)`; judged on the budget alone, three of #60's
  four batched arms would have been reported as resolved savings that are
  drift. Any future experiment comparing power across windows needs at least
  two passes per condition and a pre-registered repeatability floor.
  The drift is **not** a thermal ramp and its source is NOT identified
  (follow-up #67).
- `docs/design-wake-word-slice.md`: roadmap row 6 and stub 4 record #60's
  result (PR #68). The document had still asserted Stage 6's energy was NOT
  measured and that the trade-off needed a better instrument than Stage 5's.

### Unchanged — still NOT measured
- **Boundaries 1 (inference-only) and 2 (per-subsystem) energy**: no rail
  sensing. No difference in #60 is attributed to any subsystem, including the
  38 mW saving.
- Per-inference energy: every figure is average power × duration.
- Instrument absolute calibration and meter self-consumption: NOT
  characterized; the latter is part of the boundary as wired.
- Issue #3's Stage 7 (second low-power target) and Stage 8 (OpenTelemetry
  export) remain unstarted, so the platform's portability claim is still
  untested on a second device.

## [0.10.0] - 2026-10-30

Two pre-registered board experiments answered, and the measurement side of
the bench gains an automated instrument.
- **DDR:** the memory level is a second, causal route into the ~33.5 ms
  ResNet50 call — the first route (#24's CPU placement) is no longer the only
  explanation.
- **Energy:** whole-device energy is now logged automatically at 100 Hz
  instead of read off a meter by eye, and the method is adopted: the error
  budget falls from ~1.9% to ~0.017% per window and reproduces every resolved
  Stage 5 result.
- **Harness:** per-call placement recording reaches both multicontext modes,
  with the placement-attribution protocol pre-registered.

### Added
- ResNet50 DDR level as a causal route (#41, #53, #54), pre-registered
  (`docs/preregistration-resnet50-ddr.md`, merged before any measured run).
  - `scripts/resnet50_ddr_board.sh`: arms `D1320` / `D2736` pin the `dmc`
    devfreq min and max (governor untouched) plus a `DO` control that restores
    the original values, each with a restore trap; a failing arm returns so the
    registered schedule continues.
  - `scripts/resnet50_ddr_analyze.py`: the registered rules, including
    pin-not-held as an invalid run rather than a prediction outcome.
  - Results (`docs/results-resnet50-ddr.md`): with the submitter on the A72 at
    2208 MHz, `dmc` pinned to 1320 MHz puts the call at 33.46/33.26 ms and
    2736 MHz at 26.43/25.94 ms — the manipulation adds 7.03/7.31 ms. All six
    invocations valid, P1–P5 PASS in both passes, `ddr_second_route: true`.
  - #24's association between cold-start calls and a low DDR level is now a
    demonstrated cause. It does not re-decide #17, whose slow repeats stay
    placement-favoured.
- FNB58 bench-side power logger (#55, #57): `scripts/fnb58_logger.py` streams
  100 samples/s of V/I/P from a FNIRSI FNB58 over USB HID **from the bench
  host**, so the device under test is unperturbed.
  - Per-packet CRC-8 verified live; the four samples in a packet share one
    host timestamp, and that is stated rather than smoothed over.
  - The meter exposes no energy register, so host-side integration belongs to
    whichever experiment pre-registers it.
  - `hidapi` is a bench-only dependency, lazy-imported so container tests run
    without it; it is deliberately absent from `requirements.txt`.
- Automated whole-device energy, superseding Stage 5's ΔAh-by-eye (#56, #58,
  #59), pre-registered (`docs/preregistration-fnb58-energy.md`, merged before
  any measured window).
  - `scripts/host_board_clock_offset.py` bounds the board−host clock offset by
    ssh round-trip time, probed before and after every window.
  - `scripts/fnb58_energy_analyze.py` holds the registered constants and
    rules: per-packet power, trapezoidal integration with a coverage-gap rule,
    the per-window uncertainty budget, and eight validity checks.
  - Results (`docs/results-fnb58-energy.md`): three valid windows, P1–P5 all
    PASS. Idle 3.0031 ± 0.0005 W, continuous listening 3.2852 ± 0.0006 W,
    idle with user audio units stopped 2.9712 ± 0.0005 W; the pipeline
    increment is +0.3140 ± 0.0011 W. `question_answered`, `method_adopted`
    and `instrument_consistent` all hold.
  - The budget drops from Stage 5's 1.60–1.95% to 0.0150–0.0177% per window:
    operator read slop is gone, and measured clock alignment is ~90% of what
    remains. 0 CRC-bad packets in 152 309 over 6092 s.
  - The daemon/session increment E3 − E1 is now resolved at
    −0.0319 ± 0.0010 W, which Stage 5 could not resolve. It is **not**
    attributed to the audio daemons: the two idle configurations differ in two
    ways at once.
  - Boundaries 1 and 2 remain NOT measured, and no figure is a per-inference
    measurement.
- Placement attribution for #17's slow thread-mode repeats (#44, #52),
  pre-registered (`docs/preregistration-multicontext-placement.md`) with
  `scripts/multicontext_placement_board.sh` and
  `scripts/multicontext_placement_analyze.py`. The protocol is registered and
  its harness is merged; the board run has not been performed.

### Changed
- `multicontext_experiment.py` `run.json` schema `multicontext-0.3` →
  `multicontext-0.4`: `--record-placement` reads the placement before and
  after every worker call in **both** thread and process modes. The probes sit
  outside `t_submit..t_complete` but inside the throughput window, which is
  disclosed rather than hidden.
- `process_parallel_experiment.py` rejects `--record-placement` on its own
  orchestrator path, where the resulting `run.json` coverage map would
  contradict gate G5.
- `fnb58_energy_analyze.py` derives `question_answered` from the full
  registered conjunction — every window valid **and** P1–P5 each resolved —
  instead of window validity alone, which would have called a run with a
  FAILED prediction answered. Caught in review of #59; the measured report is
  byte-identical either way.

### Documentation
- README links the five documents added since 0.9.0 (the DDR and FNB58
  pre-registrations and results, and the placement-attribution
  pre-registration), restoring the convention that every design,
  pre-registration and results document is reachable from it.
- The camera note points at the Radxa Camera 4K instead of the unverified
  P5V04A (#51).
- CHANGELOG comparison links are restored: 0.8.0 and 0.9.0 were released
  without them, so `[Unreleased]` still compared against 0.7.0.

## [0.9.0] - 2026-10-27

The engine backlog (#24, #20, #25, #14, #15): four pre-registered board
experiments and the first portable engine interface.
- **Placement:** the submitting thread's CPU cluster, not the interpreter,
  sets ResNet50's host-side call time.
- **Contention:** the CPU and the NPU slow each other through the memory
  system.
- **Engine:** the multicontext engine gains a multi-process mode and a second
  (ONNX Runtime) backend.
- **Schema promotion:** the clock-namespace convention was evaluated for
  promotion to schema and stays a documented convention.

### Added
- ResNet50 single-context bimodality (#24, #42), pre-registered
  (`docs/preregistration-resnet50-bimodality.md`).
  - `benchmark.py --cpus` (affinity set before the backend loads, verified via
    `Cpus_allowed_list`) and `--record-placement`: per call, outside the timed
    region, the calling thread's CPU, its policy frequency, and the DDR and
    NPU devfreq.
  - Results (`docs/results-resnet50-bimodality.md`): #17's two levels are the
    two CPU clusters. Pinned to the A72 the call takes 25.9/26.3 ms; pinned to
    the A53, 33.7/33.7 ms; each is unimodal. P1–P5 and P7 passed; P6 was not
    testable.
  - Residual: DDR at 1320 MHz also slows an A72 call to ~33–36 ms (#41).
- STREAM co-run (#20, #43), pre-registered (`docs/preregistration-stream-corun.md`).
  - `make stream-build`: unmodified STREAM 5.10, SHA256-pinned, built
    byte-reproducibly in the pinned arm64 container.
  - `scripts/stream_corun.py`: STREAM on the four A72 cores against ResNet50
    with its submitter on the A53 cluster.
  - Results (`docs/results-stream-corun.md`): contention in both directions.
    STREAM's Triad rate falls to ×0.825; the RKNNLite call slows ×1.09 and
    the vendor `rknn_run` ×1.06. P1–P3 and checks M1–M3 passed.
  - `memory_bandwidth` is now "STREAM-reported CPU-side bandwidth + co-run
    interaction"; the NPU's own bandwidth demand stays NOT measured.
- `multicontext_experiment.py --processes` (#25, #45): one Python process per
  context, a stdin barrier start, per-worker `requests.jsonl` shards merged by
  the parent, the same artifacts and arm matrix. Thread mode stays the
  default.
  - Board validation (`docs/preregistration-multicontext-processes.md`, dated
    section of `docs/results-process-parallelism.md`): processes reproduce
    #18 (×1.40/×1.42). Pinned threads reach ×1.37/×1.40, so P2 and P3
    failed.
  - For ResNet50, #17's thread ceiling fits placement, not the interpreter
    (#44).
- Engine interface v0.1 (#14, #46, #47; `docs/design-engine-interface.md`):
  - lifecycle, request states, and capability negotiation (requested /
    accepted / rejected / unknown);
  - two clock namespaces with no cross-domain arithmetic;
  - submission modes, the output contract and artifacts.
  - `infer_all()` on both backends returns every output, in order, with its
    shape.
  - `scripts/engine.py` provides `OutputTensor`, `Stamp` (refuses
    cross-namespace subtraction), the capability record, and `engine.py
    check`, an artifact and timing-semantics conformance checker.
- ORT as a second backend (#15, #47, #49):
  - `multicontext_experiment.py --backend ort`, where NPU core masks are
    rejected capabilities;
  - `--backend-timestamps`: ORT profiler times in a per-context namespace.
  - `engine.py promotion` evaluates #15's schema-promotion checklist.
  - Results (`docs/results-schema-promotion.md`): items 1, 2 and 4 pass on
    artifacts from both backends. Item 3 (non-blocking submission) fails, so
    the convention is not promoted (#48).

### Changed
- `benchmark.py` summary schema 1.2 → 1.3: adds `cpus_requested` /
  `cpus_allowed`, `cpufreq_pre/post` and the optional per-call placement
  fields. Older summaries still verify; `recompute_summary.py` checks every
  recorded CPU against the verified affinity.
- `infer()` returns the output of single-output models, as before, and now
  raises on a multi-output model instead of silently taking `outputs[0]`.
- `multicontext_experiment.py` `run.json` schema `multicontext-0.3`:
  - adds `execution_mode`, per-worker records, CPU affinity, `clocks` and
    `capabilities`;
  - requires one loaded runtime across all contexts;
  - leaves RKNN analyses byte-identical.
- The CPU-affinity helpers (`parse_cpu_list`, `cpus_allowed`,
  `cpufreq_snapshot`, `pin`) live in `benchmark.py`. `stream_eval.py`'s
  inline copy of `pin` is replaced by the shared one.
- `process_parallel_experiment.py`: optional CPU affinity for the vendor
  binary; Python workers write `requests.jsonl` shards plus `worker.json`.

### Documentation
- #18's interpretation 1 and #17's follow-up note are qualified with forward
  pointers: under pinning, process isolation is worth ~3% for ResNet50.
- `docs/methodology.md` documents placement recording and the
  memory-bandwidth label. README links every new design, pre-registration and
  results document.

## [0.8.0] - 2026-10-26

The KWS slice gains duty cycling (Stage 6): batching the pipeline's work,
measured as power-state residency and latency, with energy explicitly NOT
measured. A workload research suite roadmap is integrated, and the evidence
verifier now checks the raw samples themselves.

### Added
- KWS Stage 6 (#3, #40): duty cycling by burst evaluation with capture
  always on, pre-registered (`docs/preregistration-kws-stage6.md`, pushed
  before any measured run).
  - Twelve unattended 600 s runs in two seeded passes:
    - an idle reference and a continuous baseline;
    - compute bursts of 200 ms and 1 s (`live_eval.py --burst-ms`);
    - ALSA periods of 200 ms and 1 s.
  - Results (`docs/results-kws-stage6.md`):
    - **Decisions invariant:** 149,760 windows recomputed offline with
      bit-identical logits.
    - **Work and idle depth unchanged:** A72 busy share (0.043–0.047) and
      `cpu-sleep` share (0.949–0.954) did not move in any arm.
    - **Wakeups fall:** A72 idle entries went from 409–461/s to
      176–213/s with a 1 s period (idle reference: 157–191/s).
    - **NPU runtime PM:** active share went from 0.993 to 0.915–0.942
      with 1 s batches.
    - **Latency cost:** median sample-to-decision latency went from
      4.0 ms to 94.5–598 ms.
    - **Predictions:** P1–P8 passed. W2 passed: waking the NPU adds about
      3 ms per call. W1 failed: the NPU occasionally suspends even at
      10–500 ms gaps.
  - `scripts/residency.py` (stdlib): snapshot and delta of OS power-state
    counters readable without root (cpuidle, cpufreq, devfreq, runtime PM,
    interrupts, context switches). These are counters, not power.
  - `live_eval.py`:
    - per-window sample-to-decision latency from the driver's
      (hw_pos, t_hw) pair, which includes the DMA-buffer wait that
      acquisition-to-decision latency hides;
    - residency snapshots around each run;
    - `--mode recompute` for the bit-for-bit invariance check.
  - New Stage 6 scripts:
    - `scripts/kws_stage6_board.sh`: the unattended protocol, run under a
      keeper ssh session;
    - `scripts/npu_wake.py`: NPU wake-up after idle gaps;
    - `scripts/kws_stage6_analyze.py`: the pre-registered decision rules.
      Missing or malformed evidence fails a prediction instead of
      crashing the report.
- Workload research suite roadmap (#37, #39): `docs/design-workload-suite.md`
  adapts an external 9-workload proposal (MobileNetV2 → YOLO11 → YAMNet →
  segmentation → Whisper). It includes phase gates, an adapter contract
  layered over #14, and RK3576 support statuses corrected against the pinned
  zoo commit. MobileNetV2 is tracked in #38.

### Changed
- `scripts/recompute_summary.py` (#39) now also checks that the raw samples
  are sound:
  - stage times are finite and non-negative;
  - each (run, iteration) pair is unique and contiguous;
  - runs are consistent with `run_reports`;
  - `correct` implies `finite` and `shape_ok`;
  - `--min-repeats` (default 3) enforces G4's three runs in `make verify`
    and `make evidence`; the CI smoke run passes 1.

### Documentation
- README and the KWS roadmap updated for Stage 6 (#40).

## [0.7.0] - 2026-10-22

The KWS vertical slice gains its first measured energy figures: whole-device
energy at boundary 3 (the board's DC input), pre-registered, operator-read,
and reported with an explicit error budget. Boundaries 1–2 stay NOT measured.

### Added
- KWS Stage 5 (#3, #33): three ~30-minute energy windows at the board's DC
  input via an inline DROK USB tester read by eye at board-logged marks
  (UTC + `CLOCK_MONOTONIC` + CPU/NPU/DDR frequency snapshots).
  - Pre-registration committed before any run; Addendum 1 committed before
    any measured window after a timed calibration showed the meter exposes
    only a 1 mAh charge accumulator, no Wh register: the direct measurand is
    ΔAh, energy is DERIVED (ΔAh × mean spot V) with the voltage term added
    to the ±10 s/read + quantization budget.
  - Results (`docs/results-kws-stage5.md`): idle 2.978 ± 0.048 W; continuous
    listening 3.270 ± 0.064 W = 3.27 ± 0.06 Wh per hour, 130.8 ± 2.6 mJ per
    40 ms window (derived from average power, not per-inference); pipeline
    increment E2−E3 = +0.304 ± 0.116 W, resolved; audio-daemon increment
    E3−E1 not resolved. Pre-registered predictions P1–P3 all passed.
  - `scripts/kws_stage5_board.sh`: short-lived board helpers (energy-window
    marks, E1/E3 state checks, user-audio-unit stop/restore, detached
    Stage 4b-equivalent pipeline with mixer guard), resolving sound cards by
    name — card indices proved enumeration-order per boot.
  - `scripts/kws_stage5_analyze.py`: stdlib-only analysis implementing the
    pre-registered decision rules; operator reads + marks committed as the
    measurement record in `docs/kws_stage5/reads.json`.
  - Findings: with no login session the board idles at the greeter, so each
    ssh spawns a fresh `systemd --user` manager (stopped audio units do not
    stay stopped across sessions; E2/E3 held a keeper session); all three E2
    instantaneous spot currents exceed the window average.

### Documentation
- CLAUDE.md: removed the stale release-deferral note (#34, #35).
- README.md: brought up to the current repository state — board bring-up
  reflected as completed (gates B1–B3), documentation links for the board
  baseline and KWS Stages 1–5, missing make targets documented, obsolete
  "Review limitation" and v0.1-specific phrasing removed (#34, #36).

## [0.6.0] - 2026-10-22

The keyword-spotting vertical slice, Stages 0–4b: from a pinned MLPerf Tiny
DS-CNN through corpus accuracy, on-board feature extraction, a streaming
detector, and live microphone acquisition with a bit-faithful silent
reference channel.

### Added
- Wake-word direction (#3) scoped in `docs/design-wake-word-slice.md`: the
  first vertical slice, a correctness contract, out-of-scope issue stubs
  (live audio, streaming, energy, duty cycling, second target,
  OpenTelemetry), all three energy boundaries marked NOT measured, and a
  staged roadmap with one decisive measurement per stage.
- MLPerf Tiny keyword-spotting slice (Stage 0): `make kws-build` (pinned
  TF 2.15.1 + tf2onnx 1.16.1 image, `Dockerfile.kws`) and `make kws`.
  These fetch the SHA256-pinned mlcommons/tiny v1.1 DS-CNN SavedModel and
  the reference submission's int8 MFCC sample. The ONNX export is
  byte-reproducible after renaming tf2onnx's run-varying generated names;
  ORT matches TensorFlow at 1.5e-10. The stored
  input, ORT reference, and simulator-scaled tolerance (atol=3e-4, rtol=0)
  are produced, and the model is converted unquantized for rk3576
  (`scripts/prepare_kws.py`). `make kws-host` runs the ORT host gate.
- `benchmark.py --tolerance-basis`: embeds a per-workload justification
  and refuses an rknn run whose enforced atol/rtol differ from it.
- `scripts/simulator_tolerance.py`: the simulator-scaled tolerance contract,
  now shared by the ResNet50 and KWS workloads.
- KWS Stage 1 (#3): an fp16-fit correctness contract, pre-registered and
  pushed before its board run.
  - `make kws-logits` strips the trailing Softmax
    (`prepare_kws.strip_softmax`, `--stage logits`) and writes the ORT fp32
    reference logits.
  - The justification sets the tolerance scale to max(simulator deviation,
    fp16 output rounding floor), giving atol = 0.05 and rtol = 0
    (`justify(floor=...)`).
  - The RKNN is converted as before. `make kws-logits-host` runs the host
    gate.
- `scripts/fp16_output_stage.py`: fp16 ULP/floor helpers, a host softmax
  with an analytic relative bound p·(e^{2δ}−1), the contract P fp16 softmax
  output bound max(2⁻¹⁴, ulp₁₆(p)), an output-stage description, and a probe
  analysis CLI.
- `probe_output.py --record-outputs` stores each call's output vector.
- KWS Stage 2 (#3): a fixed corpus, pre-registered and pushed before its
  board run.
  - `make kws-corpus` fetches Speech Commands v2 in-container, pinned to
    TFDS `checksums.tsv`. It rebuilds MLPerf Tiny's `kws01` list (the first
    1000 TFDS test clips) without TFDS, verified against all 1000 upstream
    labels. It generates MFCC features once with the reference TF ops.
    These agree with upstream's int8 EEMBC bins within 1 LSB on every
    element.
  - The same target draws a train-split int8 calibration set (10 per class,
    seed 2) (`scripts/kws_corpus.py`).
  - `make kws-i8` converts the logits model with `convert_rknn.py
    --dataset`.
  - `scripts/corpus_eval.py` adds four modes:
    - `run`: ORT/RKNNLite over the corpus, raw rows only;
    - `host`: per-clip fp32 references;
    - `contract`: simulator-derived per-clip contract L tolerances;
    - `analyze`: Wilson intervals, exact McNemar, confusion matrices,
      contracts L and P per clip.
  - `simulator_tolerance.rk3576_simulator()` builds once for many
    inferences, fp16 or int8.
- KWS Stage 3 (#3): on-board MFCC extraction as a timed stage,
  pre-registered and pushed before the host equivalence check and the
  board run.
  - `scripts/mfcc.py` is upstream's MFCC front end in NumPy alone, so the
    board venv needs no new package. It is now the single source of the
    MFCC parameters and `decode_wav` for `kws_corpus.py`, whose TF graph
    gained a float64 mode.
  - `make kws-stage3-clips` rebuilds only the kws01 WAVs from the test
    archive (`kws_corpus.py --stage clips`, no TensorFlow), checked against
    Stage 2's clip and WAV hashes.
  - `scripts/pipeline_eval.py` adds four modes:
    - `tolerance`: a seeded 100-clip subset, and contract F's feature
      tolerance (atol 0.002) from TF's own float32-vs-float64 error on the
      900 held-out clips, with a discrimination check against wrong front
      ends;
    - `contract`: Stage 2's per-clip contract L for the subset;
    - `run`: WAV decode, waveform, MFCC, inference call, and argmax,
      timed per clip under a verified CPU affinity;
    - `analyze`: contracts F and L per clip and the per-stage latency
      split.
  - `scripts/kws_stage3_board.sh` holds the board protocol: A72, A53, and
    unpinned placements, each with an invocation and a repeat.
- KWS Stage 4 (#3): a deterministic-playback streaming pipeline. The
  parameters, decision rules, and expected-events manifest were frozen and
  pushed before any evaluation-stream run.
  - **One timestamp domain:** detection latency is measured on the stream's
    sample clock, from event onset to the end sample of the deciding
    window. Wall-clock stage times are recorded separately and never enter
    it.
  - `make kws-stage4-streams` builds two disjoint, byte-reproducible streams
    of 663.7 s each from the TFDS-pinned archives. kws01 is excluded.
    - They are split by speaker, by silence clip, and by noise-recording
      half.
    - Each holds 200 keyword positives, 100 `_unknown_` negatives, 164
      `_silence_` clips, and about 200 s of `_background_noise_` sections.
    - The committed manifests and hashes are in `docs/kws_stage4/`.
  - `scripts/stream_eval.py` adds four modes:
    - `build`: constructs both streams;
    - `run`: a file-fed ring buffer and a 1 s window every 40 ms through
      Stage 3's MFCC and model, then a host softmax and the detector
      (smoothing, threshold, refractory), with per-window raw rows and a
      verified CPU affinity;
    - `tune`: the parameter grid, on the development stream only;
    - `analyze`: the per-event ledger, misses (Wilson), false activations
      per hour (exact Poisson), the latency distribution, host vs board
      (exact McNemar), determinism, and throughput.
  - Frozen on the development stream: smoothing 5 windows, threshold 0.85,
    refractory 2.0 s (`docs/kws_stage4/frozen_parameters.json`).
  - `scripts/kws_stage4_board.sh` holds the board protocol: two A72-pinned
    invocations over the evaluation stream.
  - Post hoc, analysis side only: a per-miss cause breakdown, the
    aligned-window model accuracy, and an online-vs-offline breakdown
    (states, decision times and classes, float64 score differences).
- KWS Stage 4b (#3): live microphone acquisition, pre-registered and
  pushed before the registered board runs.
  - **edge-audio** (C11 deterministic audio-ingest boundary) was evaluated
    and adopted. It is a git submodule at the repository root,
    `edge-audio/`, pinned to `23b64ff`.
  - `capture/ea_capture.c` provides two source adapters on one edge-audio
    stream:
    - an ALSA adapter for the ES8388 at `hw:1,0`, 16 kHz mono S16_LE
      native, with period 320 and buffer 3200;
    - a paced-WAV adapter, which releases 320 samples per 20 ms on absolute
      `CLOCK_MONOTONIC`.
  - Records from `ea_capture`:
    - Each frame carries an anchor joining the capture sample clock to
      `CLOCK_MONOTONIC`.
    - ALSA overruns are measured from the hardware pointer and announced
      as edge-audio gaps.
    - Frames and events go to stdout as 56-byte records.
  - `make capture-build` (`scripts/build_capture.sh`) builds it in the
    pinned arm64 bookworm image, because the board lacks CMake and ALSA
    headers. The same container runs edge-audio's ctest suite (15/15). A
    provenance JSON records the commit, sources, toolchain, and binary
    SHA256.
  - `scripts/live_eval.py` adds three modes:
    - `soak`: capture only;
    - `run`: Stage 4's frozen detector on live frames, with the window
      grid on the capture clock, gap-aware smoothing, and per-window
      acquisition-to-decision latency and cpufreq;
    - `analyze`: loss accounting against events, the clock fit, latency
      distributions, comparison with Stage 4, and alignment of the
      operator's played-back reference.
  - `scripts/kws_stage4b_board.sh` holds the board protocol: soak, ambient,
    two injections, and `playback` for the operator.
  - `make kws-stage4b-analyze` produces the analysis.
- KWS Stage 4b addendum (#3): a silent played-back reference channel and
  the operator session's audio findings. The channel definition was pushed
  before the registered run; the registered rules are unchanged.
  - `capture/es8388_loopback.conf`: 2-channel `route` views of `hw:1,0`
    (`es8388_lb_capture`, `es8388_lb_play`) for the SAI1 wired digital
    loopback, loaded through `ALSA_CONFIG_PATH`. They map channels only.
  - `scripts/loopback_probe.py` has three modes:
    - `probe`: plays a slice of the evaluation stream while recording;
    - `check`: checks a capture against the slice by envelope time scale,
      fixed-lag window correlation, and bit identity, and fails on any
      `arecord`/`aplay` xrun;
    - `level`: per-channel capture levels; `--require-signal` detects
      digital zero.
  - `scripts/kws_stage4b_board.sh`:
    - every case applies a mixer spec read back and guarded (`Headset Mic`
      off, PGA, differential mux), with a 10 s guard logged to
      `mixer_guard.log`;
    - the user PipeWire/WirePlumber units (and their sockets) are stopped
      around captures and restored;
    - `amixer contents` of cards 1 and 2 is saved before and after;
    - the SAI loopback is disabled during a running capture, and the ADC
      must deliver non-zero samples before a microphone run;
    - new cases `playback-acoustic`, `playback-loopback` (with a pre-flight
      probe), and `loopback-bringup`.
  - `live_eval.py --mode analyze` implements the registered playback
    comparison: the alignment acceptance rule, exact McNemar on misses and
    the exact conditional binomial on false activations vs Stage 4, the
    both-hit latency, and a delivered-vs-reference identity check. The run
    path is unchanged.

### Findings
- Upstream's `kws_ref_model_float32.tflite` is not fp32: its conv weights
  are int8 (dynamic-range quantization), so the SavedModel is the
  reference.
- Board KWS baseline (`docs/results-kws-baseline.md`):
  - Inference-call run medians: 1304.5–1357.5 µs over two invocations.
    A superseded same-day pair gave 1142–1281 µs, so variation between
    invocations exceeds variation within one.
  - The pre-registered correctness contract **failed** in all 1200
    samples, at a deterministic max_abs_error of 4.37e-4 vs atol 3e-4.
    The NPU's fp16 softmax floors tiny probabilities at 2⁻¹⁴ and returns
    the peak one fp16 step below 1.0.
  - Top-1 matched in every call. The tolerance was not widened; Stage 1
    redesigns the contract.
- KWS Stage 1 board result (`docs/results-kws-stage1.md`):
  - **The logits-level contract passed.** All 1200 samples came in at a
    deterministic 1.09e-2 against atol 0.05, with top-5 identical. A host
    softmax of the board logits reproduces every probability within 1.7%
    relative.
  - **fp16 output stage documented:** all 11 sub-normal probabilities are
    output as exactly 2⁻¹⁴, including 4 that fp16 subnormals could
    represent, and the peak sits one step below 1.0. The Stage 0 failure is
    localized to the softmax output representation.
  - **Timing:** calls without the softmax op were 150–187 µs faster than an
    A–B–A same-session control (run medians 1110–1130 vs 1280–1298 µs). This
    is host-observed call wall time.
- KWS Stage 2 board result (`docs/results-kws-stage2.md`):
  - **Accuracy on kws01 (1000 clips):** host fp32 and board fp16 both score
    919/1000 = 91.9% (Wilson 95% [90.0, 93.4]%), with identical top-1 on
    every clip.
  - **int8:** 914/1000 [89.5, 93.0]%, with 993/1000 agreement. It is not
    different from host (exact McNemar p = 0.0625).
  - **Contract L passed** per clip on all 1000 clips and 6000 calls.
  - **Contract P failed** its first independent test (349/1000 clips). It
    bounds only the output representation, while upstream fp16 logit error
    reaches ~4% relative in probability.
  - The 2⁻¹⁴ output floor occurs only on saturated clips (peak ≳ 0.999);
    the others emit fp16 subnormals.
  - The board's fp16 logits exceed the simulator's deviation on 281 clips,
    by up to 2.6×. The simulator is a scale, not a bound.
- KWS Stage 3 board result (`docs/results-kws-stage3.md`):
  - **Contract F passed:** 100/100 held-out clips, on all 18 board
    extractions and 6 host extractions. The worst element was 0.07 of
    atol 0.002. NumPy matches TF float64 to 3.7e-6.
  - **Contract L passed** on the board-extracted features: all 1800 calls,
    worst 0.45 atol_i.
  - **Latency split** (pass medians):
    - A72: MFCC 1373–1531 µs vs inference call 1140–1299 µs;
    - A53: 2488–2550 vs 2103–2199 µs.
    - Feature extraction is the largest stage. The CPU front end is ~60%
      of per-clip wall time.
  - **Placement:** every stage is 1.4–1.8× slower on A53. Unpinned is not
    distinguished from A72.
  - **Correction to Stage 2:** RKNNLite logs an NCHW→NHWC input conversion
    on every call. It lies inside `inference_us` in both stages.
- KWS Stage 4 result (`docs/results-kws-stage4.md`):
  - **Board fp16 = host fp32, decision for decision,** on the 663.7 s
    evaluation stream. Both invocations on each side were bit-identical.
  - **Missed detections:** 42/200 = 21.0% (Wilson [15.9, 27.2]%).
  - **False activations:** 17 = 92/h (Poisson [54, 148]/h). Ten were
    wrong-class during a keyword and seven came on unknown words; none came
    on silence or noise.
  - **Detection latency** (onset → decision, stream sample clock): median
    0.769 s, p95 1.196 s.
  - **The predictions missed:** misses came in above the predicted ~9–19%
    (dev 13.5%), and false activations at 17 against dev's 8. No dev-vs-eval
    difference is claimed.
  - **Model vs detector** (post hoc): the clip-aligned window is correct on
    182/200 (91.0%). 26 of the 42 misses are clips the model classifies
    correctly but whose smoothed score stayed below the 0.85 threshold.
  - **Throughput:** 274–277 windows/s on A72 against the 25 required, so 11×
    real time. MFCC is still the largest stage. 3–4 inference calls per
    invocation exceeded 40 ms, at repeatable stream positions.
  - **Decision rule 3 failed as written on the board:** the float64 scores
    differ from the x86-64 replay by ≤ 2.2e-16. Every state, decision time,
    and class is identical.
- KWS Stage 4b result (`docs/results-kws-stage4b.md`):
  - **Capture integrity:** 1 h of onboard-microphone capture (a 30 min soak
    plus a 30 min ambient run) and two real-time injections lost **0
    samples**, with 0 events. edge-audio's queue never held a frame.
  - **Capture clock:** +37 ppm against `CLOCK_MONOTONIC` (+37.4 and +36.7
    ppm in independent runs).
  - **Ambient:** **0 decisions** in 30 min (Poisson upper bound 7.4/h);
    the highest score was 0.098. All 180,000 frames were below −60 dBFS
    (max −63.5 dBFS), so the microphone's acoustic response is still
    unestablished.
  - **Injection reproduces Stage 4:** logits bit-identical on all 16,568
    windows in both runs, so every decision and ledger quantity is
    identical.
  - **Acquisition-to-decision latency:**
    - median 3.86 ms, p95 13 ms, max 414 ms;
    - the mode follows the `ondemand` governor: 3.8 ms at 2208 MHz, 13 ms
      at 408 MHz;
    - rare synchronous inference calls of up to 411.7 ms, and evaluator
      read stalls of up to 115 ms, pushed 0.02–0.04% of windows past
      40 ms, without loss.
  - **The registered L_ad maximum (< 80 ms) was missed.**
  - **Difference from Stage 4 on the injected reference:** −15.9 to +11.0
    ms per hit (median −5 ms).
  - **Played-back reference, acoustic:** four operator attempts, all
    rejected by the registered alignment rule (probe scores 0.032–0.144 vs
    0.3). The onboard microphone heard a loudspeaker once (−24.2 dBFS, both
    PGAs at step 8, `Headset Mic` off).
- KWS Stage 4b addendum (`docs/results-kws-stage4b.md`):
  - **Wired digital loopback** (SAI1 SDO0 → SDI0, not acoustic):
    - alignment accepted at 0 ppm drift;
    - delivered audio identical to the reference on all 10,619,186 samples;
    - misses 36/200 = 18.0% vs Stage 4's 42 (exact McNemar p = 0.070);
    - false activations 12 vs 17 (p = 0.46);
    - both-hit latency +18.19 ms median, exactly the window-grid phase
      (offset 91,229 ≡ 349 mod 640, so window ends fall at stream samples
      ≡ 291 mod 640); 111/157 decide at the nearest grid window;
    - L_ad median 3.86 ms, max 105 ms;
    - capture clock +37.39 ppm against `CLOCK_MONOTONIC`.
  - **The SAI is faithful only at 2 channels on both sides.** Mono playback
    on `hw:1,0` is consumed two samples per frame (a 5.25 s file plays in
    2.7 s). A mono capture beside a stereo playback is warped. The SAI mono
    switches change neither.
  - **The loopback switch latches:** `Disable` written while the SAI is
    idle is lost, and the capture input stays digital zero while the control
    reads Disable. Written during a capture, it works.
  - **The board boots routed to the headset jack** (`Main Mic` off,
    `Headset Mic` on). The registered soak and ambient runs had `Headset Mic`
    on.
  - **WirePlumber rewrote the ES8388 mixer mid-run.** The greeter's
    PipeWire pair cannot be stopped without sudo.
  - **reSpeaker XVF3800:** its processed USB outputs are not
    waveform-transparent. With verified 1× playback, the median window
    correlation stays ≤ 0.30, against 1.000 for a faithful channel. It is treated as a
    voice sensor.

## [0.5.0] - 2026-10-21

Multi-core NPU concurrency characterized: the RK3576's two NPU cores run
concurrently when the host path does not serialize them.

### Added
- NPU core-mask selection (`benchmark.py --core-mask {auto,0,1,0_1}`) with
  requested-mask provenance; G0 finding recorded: the runtime silently
  substitutes unsupported masks and exposes no accepted-mask query (#12).
- Multi-context overlap experiment (`scripts/multicontext_experiment.py`,
  #13): 5-arm matrix, randomized repeats, run/requests/analysis artifacts,
  reproducible `--reanalyze`, host-observed overlap metric, new unit
  tests for the analysis functions and worker error capture. Board result:
  no observable device-side core parallelism for the tiny CNN — separate
  cores scale 1.13× vs a 1.10× same-core control, with overlapping
  per-repeat ranges; see `docs/results-multicontext.md`.
- ResNet50 saturation test through the unchanged 5-arm matrix (#17):
  `make resnet50` fetches the SHA256-pinned rknn_model_zoo ResNet50 and
  image, converts it unquantized for rk3576, and writes the stored input,
  ORT-CPU fp32 reference, and a simulator-scaled tolerance
  (`scripts/prepare_resnet50.py`; atol=0.06, rtol=0, plus a top-1 check).
  `scripts/probe_output.py` adds an untimed board correctness probe.
  Board result over two invocations (8400 requests, all within tolerance at
  a deterministic max_abs_error of 0.0204): separate cores beat the
  same-core control in all 6 repeats (55 vs 48 rps median, non-overlapping
  ranges). That is host-visible evidence consistent with core-level
  concurrency, not proof. Scaling stays far below 2×. RKNN export found to
  be not byte-reproducible (weights identical). See
  `docs/results-multicontext-resnet50.md`.
- Process-level core-pinning control (#18):
  `scripts/process_parallel_experiment.py` runs each NPU context in its own
  process (3 arms: 1 proc @ core 0, 2 procs @ cores 0+1, 2 procs @ core 0
  control; randomized repeats; stdlib-only orchestration and analysis
  with `--reanalyze`). Two engines: the unmodified vendor `rknn_benchmark`
  C++ binary (`make rknn-benchmark` builds rknn-toolkit2 v2.3.2 in a pinned
  arm64 bookworm container), whose self-reported `rknn_run` times are kept
  in their own namespace, and barrier-started Python worker processes.
  Board result over 8 invocations: for ResNet50, separate cores beat the
  same-core control 1.73× with no Python at all and 1.42× with Python
  processes, against 1.14–1.16× with threads. The thread ceiling was mostly
  the shared interpreter. Same-core requests serialize below Python
  (vendor control 1.03×, per-call `rknn_run` doubling). For the tiny CNN,
  both two-process arms scale equally (~1.7× python, ~2× vendor), so per-call
  host work, not NPU-core occupancy, is its limit. New finding: by default
  the loader resolves the vendor binary to a second, 2.3.0
  `/lib/aarch64-linux-gnu/librknnrt.so`. The driver pins `/usr/lib` (2.3.2)
  and verifies every process's mapped runtime. See
  `docs/results-process-parallelism.md`.

## [0.4.0] - 2026-10-20

Runtime alignment and loaded-runtime provenance.

### Added
- `runtime_library` summary field: the actually loaded librknnrt path +
  SHA256 from `/proc/self/maps` — RKNNLite hard-loads
  `/usr/lib/librknnrt.so` and ignores `LD_LIBRARY_PATH`, so the pip package
  version alone does not identify the runtime.
- Runtime-aligned board invocation (librknnrt 2.3.2): outputs bit-identical
  to all 2.3.0 runs; medians 1125.2–1129.2 µs, just below the 2.3.0
  envelope. Board image identity recorded (rsdk radxa-rk3576 bookworm KDE,
  2026-01-13); hw-rev silkscreen visually confirmed as 1.12 (advertised 1.1).

## [0.3.0] - 2026-10-20

Board gates B1–B3 on the physical ROCK 4D.

### Added
- Board baseline (gates B1–B3) on the physical ROCK 4D / RK3576:
  `docs/results-board-baseline.md`. 1200/1200 NPU samples within tolerance;
  every sample's max_abs_error (4.6194e-6) is identical to the oracle's
  host-emulated FP16 deviation. Inference-call medians 1131.5–1160.2 µs
  across six runs in two invocations; a cold-boot invocation (3 further runs,
  1800 samples total) landed inside that envelope with the same uniform
  error.
- `device_probe.sh` now records NPU platform devices and DRM render nodes
  (vendor 6.1 kernels expose the NPU via DRM, not `/dev/rknpu*`).

### Changed
- Board result directories and evidence captures are gitignored, so they no
  longer mark the measured code tree dirty in `git_dirty` provenance
  (untracked non-ignored files still count as dirty, deliberately).

## [0.2.0] - 2026-10-17

Pre-board measurement validity hardening (#1, PR #2).

### Added
- Per-sample output validation outside the timed region: element count,
  finiteness (NaN/Inf fail regardless of tolerance), tolerance vs. reference;
  per-run output shape/dtype from an untimed probe call.
- Independent NumPy correctness oracle (`make oracle`): forward pass
  recomputed from ONNX initializers with no ONNX Runtime; agrees with the
  stored reference to 3.7e-9. FP16 emulation writes
  `artifacts/tolerance_justification.json`.
- Stdlib-only statistics recomputation (`make verify`): every published
  summary statistic recomputed from raw JSONL without NumPy; catches tampered
  medians, dropped samples, and `all_correct` lies.
- Checksummed raw-evidence bundle (`make evidence`): tar.gz with internal
  SHA256SUMS and external bundle checksum; refuses inconsistent evidence.
- Provenance (summary schema 1.2): immutable container image ID, fully
  resolved package set, host identity (CPU model, memory, kernel, device-tree
  model for the board), load averages before/after measurement.
- 19 stdlib unit tests: timed-boundary containment, stage-sum identity,
  warm-up exclusion, structural no-reference-in-timed-region guarantee,
  output-validation edge cases, recompute tamper detection, tolerance-basis
  staleness. CI runs oracle + tests + smoke-run recomputation.

### Changed
- Default RKNN tolerance tightened from atol=0.02 to **atol=2e-3** (~430×
  emulated FP16 deviation, ~6% of peak output magnitude); the old value was
  ~64% of peak magnitude and could not discriminate wrong outputs. The oracle
  enforces both margins; a stale justification fails an rknn run loudly.

## [0.1.0] - 2026-10-17

Initial host baseline.

### Added
- Deterministic Conv/ReLU/Conv/GlobalAveragePool ONNX model generator with
  fixed seed, stored input, reference output, and SHA256 manifest.
- Benchmark harness: monotonic `perf_counter_ns` timing of preprocess /
  synchronous inference call / postprocess; 30 warm-up + 200 measured
  iterations × 3 runs; raw JSONL samples plus summary with coverage map and
  uncertainty notes.
- Pinned Ubuntu 22.04 linux/amd64 measurement container and optional
  rknn-toolkit2 2.3.2 conversion container (G7: rk3576 artifact built;
  fp16 lowering, GlobalAveragePool decomposed by the compiler).
- Measurement methodology and uncertainty documentation; board-arrival
  integration checklist; host baseline results (gates G1–G6 passed).
- CI workflow (gates G1–G3) and labeled Claude review workflow.

[Unreleased]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.13.0...HEAD
[0.13.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jasoneplumb/rk3576-measurement-harness/releases/tag/v0.1.0
