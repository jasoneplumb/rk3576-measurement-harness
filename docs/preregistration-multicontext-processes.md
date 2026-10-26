# Pre-registration: multi-process execution mode for the multicontext engine (issue #25)

Committed and pushed before any measured run. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed run is recorded as failed. It is not re-run within this
pre-registration; any re-run would need a new, committed addendum.

## Question and scope

#18 (`docs/results-process-parallelism.md`) showed that the thread engine's
scaling ceiling was mostly the shared interpreter. Separate requested NPU cores
vs the same-core control reached:
- **1.42×** with Python processes, from `process_parallel_experiment.py`;
- **1.14–1.16×** with threads, from `multicontext_experiment.py` (#17).

#25 adds `multicontext_experiment.py --processes`:
- one Python process per context, with its own interpreter and RKNNLite;
- a barrier start;
- per-process `requests.jsonl` shards, merged by the parent;
- the same artifacts and arm matrix.

This run validates the engine on the board. Does the new mode reproduce #18's
process-level result, above the thread mode measured alongside it?

- **Claims discipline:** all quantities are host-observed. Separate cores
  beating the same-core control is consistent with device-side concurrency,
  not proof of it. Core masks are requested values (G0).
- **Timing:** per-request latency is synchronous call wall time, never NPU
  execution time.
- **Not measured:** energy, power and thermal state.

## Device under test (fixed for all runs)

- **Board:** as #24 and #20. Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12,
  kernel `6.1.84-13-rk2410-nocsf`, the same boot (2026-10-26 19:41:43).
- **Audio daemons:** the user audio units are stopped for the whole run, held
  by one keeper ssh session, and restored afterwards. The greeter's PipeWire
  pair keeps running.
- **Placement:** every invocation runs with `--cpus 4-7`.
  - The parent and every worker process are on the A72 cluster, verified per
    process (`Cpus_allowed_list`).
  - #24 showed the submitting thread's cluster sets ResNet50's call time
    (A72 ~26 ms, A53 ~34 ms). Pinning removes that source of slow repeats,
    which appeared in both #17 and #18.
  - This differs from #17 and #18, which ran unpinned.
- **Governors:** uncontrolled, as before.

## Software (fixed)

- **Code:** the runs execute at the commit that adds this file, on the board's
  checkout synced by git bundle (tracked tree clean). Every invocation records
  `git_commit` and `git_dirty`.
- **Engine:** `scripts/multicontext_experiment.py`.
  - **Thread mode** (default, unchanged) runs a context per worker thread.
  - **`--processes`** reuses `process_parallel_experiment.run_python_execution`
    (#18's engine): workers load, warm up and report READY, then are released
    by GO on their stdin.
  - **Same measured loop:** in both modes, every context runs
    `multicontext_experiment.worker`.
- **Model:** as #17/#24/#20: `artifacts/resnet50_rk3576.rknn` SHA256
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
  `random.Random(25 * 10 + pass)`; the seed is `25000 + 10·pass + (0 threads,
  1 processes)`.
  - Pass 1: threads (seed 25010), processes (25011)
  - Pass 2: processes (25021), threads (25020)
- **Settle:** 30 s before each invocation.
- **Execution:** unattended (`scripts/multicontext_modes_board.sh run-all`).
  Nobody connects to the board between the start and the computed end time.

## Measurands

- **Throughput:** per arm execution, `multicontext_experiment.arm_metrics`'s
  throughput, i.e. validated requests over the host window from the first
  submit to the last completion.
  - Per arm, the median over 3 repeats.
  - **Finding:** separate / control = median(arm 3) / median(arm 5), per
    invocation.
- **Also reported:** per-repeat throughputs, per-context p50 call times,
  fairness, and every worker's identity (pid, clock, CPU affinity, runtime).

## Predictions (drafted before any `--processes` run on the board)

Each is evaluated per pass, and is PASS only if it holds in both passes.
Missing evidence is a FAIL.

- **P1, processes mode lands near #18:** the separate/control ratio is in
  [1.32, 1.52]. That is #18's 1.417 ± 0.10.
- **P2, processes mode is above thread mode:** processes ratio − threads ratio
  ≥ 0.15, in the same pass.
- **P3, thread mode reproduces #17 (comparability check):** the thread ratio is
  in [1.05, 1.25]. #17 recorded 1.156 and 1.139.
- **P4, processes-mode repeats separate:** the slowest arm-3 repeat is above
  the fastest arm-5 repeat.
- **V, integrity:**
  - all requests correct, and exactly 1400 rows per invocation (7 contexts ×
    200);
  - clean tree;
  - parent on CPUs 4–7, and in processes mode every worker (21 per
    invocation) on CPUs 4–7 with `CLOCK_MONOTONIC`;
  - runtime `/usr/lib/librknnrt.so`;
  - the registered protocol (30 / 200 / 3, atol 0.06, rtol 0).

The rules are implemented in `scripts/multicontext_modes_analyze.py`.

> **Erratum (added 2026-10-26, after the run, at review of PR #45).** The
> row count in V above is wrong as written. "1400 rows per invocation
> (7 contexts × 200)" omits the 3 repeats. The registered implementation,
> `multicontext_modes_analyze.py` committed with this file, requires
> 7 × 200 × 3 = **4200** rows, consistent with the protocol line. The run was
> evaluated against that code, unchanged. No rule changed; only this sentence
> was wrong.

## Interpretation (fixed now)

- **The engine is validated** when P1, P2 and V pass. #25 then closes. The
  thread mode stays the default, for comparability with the recorded #13/#17
  baselines.
- **If P3 fails:** under pinning, thread mode does not reproduce #17's ratio.
  That is a finding about the thread engine under pinning, reported as such.
  It does not invalidate P1/P2, which compare modes measured together.

## Disclosures: what was seen before this file

- **Recorded evidence read to set the bands** (existing board `analysis.json`
  files, not new runs):
  - #17 threads: 1.156 / 1.139;
  - #18 Python processes: 1.417 / 1.416, in both the all-active and union
    windows.
- **Smoke (not data, commit ce85216):** both modes, 5 warm-up + 20 requests ×
  1 repeat.
  - Processes: ratio 1.387; arm 3 at 66.7 rps vs arm 5 at 48.1. 7 workers,
    all on CPUs 4–7 with `CLOCK_MONOTONIC`.
  - Threads: ratio **1.011** (arm 3 at 49.1 vs arm 5 at 48.6), below P3's
    band.
  - **Caveat:** with 20 requests, start-up skew weighs far more than in a
    200-request window.
  - **What the smoke changed:** nothing. P1–P4 and V were drafted before it
    and are unchanged.
- **Thread-mode artifacts:** the engine change keeps thread mode's
  `requests.jsonl` rows and `analysis.json` unchanged in shape. `run.json`
  moves to schema `multicontext-0.2`, which adds `execution_mode`,
  `executions` and the CPU affinity.

## Coverage — NOT measured

- Device-side core execution or timestamps; the accepted core mask (G0):
  **NOT measured**.
- NPU execution time on the device: **NOT measured**. Latencies are call wall
  time.
- GIL hold/release: not measured. In processes mode it is not applicable, with
  one interpreter per context.
- Unpinned behaviour of the new mode: not measured (pinned here, see
  Placement).
- Energy and power: NOT measured. Thermal state: NOT measured.
