# Pre-registration: attributing #17's slow thread-mode repeats to CPU placement (issue #44)

Committed and pushed before any measured run. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed run is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, committed addendum.

## Question and scope

#25 (`docs/results-process-parallelism.md`, 2026-10-26 section) found that
pinned to the A72 cluster, thread mode reaches a separate/control ratio of
×1.368–1.399 — nowhere near #17's unpinned ×1.156/×1.139 — so #18's
attribution of the thread-mode ceiling to the shared interpreter does not hold
under pinning. The recorded evidence suggests, but does not show, that #17's
slow arm-3 repeats (~55 rps vs ~63–67 rps) came from EAS placing at least one
context's host work on an A53 CPU (#24: that costs ~7.5 ms per ResNet50 call).
Neither #17 nor #18 recorded placement.

This run repeats the unpinned condition in both execution modes with
per-request placement recorded (`--record-placement`, this issue's engine
change), and tests two things:

1. **Attribution:** does per-request placement classify each arm-3 repeat's
   mode (slow vs fast) correctly?
2. **Residual interpreter effect:** among repeats whose contexts stayed on the
   A72 cluster, do processes still lead threads by the small pinned margin
   (#25: 2.4–3.5%)?

- **Claims discipline:** all quantities are host-observed. Placement is the
  submitting thread's CPU, read outside the timed interval; it is never
  device-side evidence. Core masks are requested values (G0). Latency is
  synchronous call wall time, never NPU execution time.
- **Not measured:** energy, power and thermal state.

## Device under test (fixed for all runs)

- **Board:** as #24, #20 and #25. Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12,
  kernel `6.1.84-13-rk2410-nocsf`.
- **Audio daemons:** the user audio units are stopped for the whole run, held
  by one keeper ssh session, and restored afterwards. The greeter's PipeWire
  pair keeps running.
- **Placement:** every invocation runs **unpinned** (no `--cpus`), the #17/#18
  condition. `run.json` must record `cpus_requested: null`. EAS is free to
  place every context; `--record-placement` records where it did.
- **Governors:** uncontrolled, as before.

## Software (fixed)

- **Code:** the runs execute at the commit that adds this file (or a later
  main commit that changes none of the registered scripts), on the board's
  checkout synced by git bundle (tracked tree clean). Every invocation records
  `git_commit` and `git_dirty`.
- **Engine:** `scripts/multicontext_experiment.py` with `--record-placement`
  (#44): per request, `benchmark.Placement` is read just before and just
  after the call — outside the `t_submit..t_complete` interval, so latency is
  unaffected, but inside the arm's host window, so throughput carries the
  probe cost (4 procfs/sysfs reads per boundary; expected well under the
  ~13% gap between the two modes being classified).
  - **Thread mode** (default): a context per worker thread; the probe reads
    `/proc/thread-self/stat`, which resolves per calling thread.
  - **`--processes`**: one worker process per context; each worker constructs
    its own probe.
  - **Same measured loop:** in both modes, every context runs
    `multicontext_experiment.worker`.
- **Model:** as #17/#24/#25: `artifacts/resnet50_rk3576.rknn` SHA256
  `0f754bf5…df120`, input `e912d821…a394c`, reference `d1ea19f0…c405e`,
  atol 0.06, rtol 0.
- **Runtime:** librknnrt 2.3.2 at `/usr/lib/librknnrt.so`, SHA256
  `d31fc19c…738e8`. It must be uniform across every context of an invocation.
- **Protocol per invocation:**
  - the 5-arm matrix of #17: core 0, core 1, cores 0+1, mask 0_1, and the
    same-core control 0+0;
  - 30 warm-up + 200 requests per context;
  - 3 repeats with the arm order shuffled by the invocation seed.

## Invocations and schedule

- **Passes:** two passes, each running one thread-mode and one processes-mode
  invocation. The mode order is shuffled per pass by
  `random.Random(44 * 10 + pass)`; the seed is `44000 + 10·pass + (0 threads,
  1 processes)`.
  - Pass 1: processes (seed 44011), threads (44010)
  - Pass 2: threads (seed 44020), processes (44021)
- **Settle:** 30 s before each invocation.
- **Execution:** unattended (`scripts/multicontext_placement_board.sh
  run-all`). Nobody connects to the board between the start and the computed
  end time.

## Measurands and registered classification

Implemented, before the run, in `scripts/multicontext_placement_analyze.py`.
The analyzer recomputes throughput from `requests.jsonl` (validated requests
over the host window from first submit to last completion — the
`arm_metrics` definition).

- **Clusters:** CPUs 0–3 are the A53 cluster, CPUs 4–7 the A72 cluster
  (RK3576).
- **Per request:** the request's thread was *seen on A53* when `cpu_before`
  or `cpu_after` is in 0–3.
- **Per context, per arm-3 repeat:** `a53_fraction` = the fraction of its 200
  requests seen on A53.
- **Repeat placement class:** an arm-3 repeat is **A53-attributed** when any
  of its contexts has `a53_fraction ≥ 0.25`.
- **Repeat speed class:** an arm-3 repeat is **slow** when its throughput is
  below **60.0 rps** — between #17's slow mode (54.5–55.1 rps) and the pinned
  thread band (63.0–67.0 rps, #25).
- **Also reported:** per-arm per-repeat throughputs and `a53_fraction` for
  every arm, medians, and the frequency fields (descriptive only; no rule).

## Predictions (drafted before any `--record-placement` run on the board)

P1, P2 and V are evaluated per pass and are PASS only if they hold in both
passes; P3 pools both passes. Missing evidence is a FAIL.

- **P1, placement predicts speed:** in every invocation, every arm-3 repeat's
  speed class equals its placement class (slow ⇔ A53-attributed).
- **P2, a residual interpreter effect remains:** per pass, over the arm-3
  repeats that are NOT A53-attributed, median(processes) / median(threads) is
  in **[1.00, 1.07]** (#25 measured 1.024 and 1.035 pinned). A pass where
  either mode has no clean arm-3 repeat is missing evidence, hence FAIL.
- **P3, threads land on A53 more often:** pooled over both passes, thread
  mode has strictly more A53-attributed arm-3 repeats than processes mode
  (#17 threads: 4 of 6 repeats slow; #18 unpinned Python processes: 1 of 6).
  Zero A53-attributed repeats anywhere fails P3 and is itself a finding
  (the bimodality did not recur unpinned).
- **V, integrity:**
  - all requests correct, and exactly 4200 rows per invocation (7 contexts ×
    200 × 3 repeats);
  - clean tree;
  - unpinned (`cpus_requested: null`), `record_placement: true`, and every
    row carrying all eight placement fields with `cpu_before`/`cpu_after`
    integers in 0–7;
  - model/input/reference SHA256 equal to the registered values above, and
    the loaded runtime exactly `/usr/lib/librknnrt.so` with the registered
    SHA256 (the full hashes are pinned in the analyzer);
  - the registered protocol (30 / 200 / 3, atol 0.06, rtol 0);
  - in processes mode, 21 workers per invocation, every one on
    `CLOCK_MONOTONIC`.

## Interpretation (fixed now)

- **P1 passes:** #17's slow repeats are attributed to A53 placement; #18
  interpretation 1 stays qualified as written in #25.
- **P1 fails with slow-but-clean repeats:** placement is NOT the whole
  explanation; whatever else slows those repeats (frequency, DDR, interpreter)
  is an open question for a new issue — the frequency fields are reported but
  carry no registered rule.
- **P2 passes:** a small residual interpreter effect persists unpinned,
  consistent with #25's pinned 2–3%.
- **P3 passes/fails:** a descriptive answer to "does EAS treat the two modes
  differently"; either way the *why* (the issue's open question) stays open —
  this run records placement, not the scheduler's reasons.

## Disclosures: what was seen before this file

- **Recorded evidence read to set the thresholds** (existing board artifacts,
  not new runs):
  - #17 threads, arm-3 repeats: 55.1 / 63.7 / 55.0 and 63.0 / 55.0 / 54.5 rps;
  - #25 pinned threads arm-3: 63.0–67.0 rps; pinned processes/threads ratios
    1.024 / 1.035;
  - #24: A53-submitted ResNet50 calls cost ~7.5 ms more; #18: 1 of 6 unpinned
    separate-cores Python-process repeats slow.
- **Probe overhead:** `--record-placement` throughput includes the per-request
  probe reads, so it is compared against the registered 60.0 rps threshold,
  never against #17/#25 figures directly. The smoke (below) is the only
  pre-run look at that overhead.
- **Smoke (not data):** before `run-all`, `multicontext_placement_board.sh
  smoke` runs both modes at 5 warm-up + 20 requests × 1 repeat to verify the
  engine path and the placement fields on the board. Its throughputs are not
  evidence (the 20-request window understated thread mode badly in #25's
  smoke) and no rule may change after it. If the smoke changes anything, that
  is disclosed in the results document.

## Coverage — NOT measured

- Device-side core execution or timestamps; the accepted core mask (G0):
  **NOT measured**.
- NPU execution time on the device: **NOT measured**. Latencies are call wall
  time.
- CPU migration *inside* a call: not observed (placement is read before and
  after, outside the timed interval).
- Why EAS places a context where it does (scheduler state, utilization
  signals): **NOT measured**; this run records outcomes only.
- GIL hold/release: not measured. In processes mode it is not applicable, with
  one interpreter per context.
- Energy and power: NOT measured. Thermal state: NOT measured.
