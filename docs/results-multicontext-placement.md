# Unpinned multicontext placement — 2026-10-30 (issue #44)

Pre-registered in `docs/preregistration-multicontext-placement.md` (commit
6e2d4de, merged before any measured run). The board ran detached from
22:04:56Z to 22:15:35Z: 4 invocations (2 passes × 2 execution modes) in the
registered order with the registered seeds, each the 5-arm ResNet50 arm matrix
of #17 **unpinned**, 30 warm-up + 200 requests per context × 3 repeats —
16 800 validated requests in all. Every invocation recorded `git_commit`
f3c6d4d with a clean tracked tree and was **valid as registered**.

All quantities are host-observed. Placement is the submitting thread's CPU,
read just before and just after each call, outside the timed interval; it is
never device-side evidence. Throughput is recomputed by the analyzer from
`requests.jsonl` over the host window from first submit to last completion.
Core masks are requested values (G0). Energy, power and thermal state are NOT
measured.

## Headline

**Placement explains the slow/fast split completely: 12 of 12 arm-3 repeats
were classified correctly.** Every slow repeat was A53-attributed and every
fast repeat was not, so #17's slow thread-mode repeats are attributed to EAS
placing at least one context's host work on an A53 CPU.

The second registered question could **not** be answered. Thread mode produced
**zero** clean (non-A53-attributed) arm-3 repeats in either pass — 6 of 6 were
A53-attributed — so the residual interpreter effect has no unpinned baseline to
measure against, and P2 fails for missing evidence as registered.

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| P1 | every arm-3 repeat's speed class equals its placement class (slow ⇔ A53-attributed) | 12/12 correct in all 4 invocations | **PASS** |
| P2 | per pass, over non-A53-attributed arm-3 repeats, median(processes)/median(threads) in [1.00, 1.07] | undefined both passes: thread mode had no clean repeat | **FAIL** (missing evidence) |
| P3 | pooled, thread mode has strictly more A53-attributed arm-3 repeats than processes | threads 6, processes 1 | **PASS** |
| V | integrity (see below) | all 4 invocations valid | **PASS** |

## Arm-3 repeats: placement against speed

The registered classifiers: a repeat is **slow** below 60.0 rps, and
**A53-attributed** when any of its contexts has `a53_fraction` ≥ 0.25.

| Invocation | Repeat | Throughput | `a53_fraction` (ctx0 / ctx1) | Slow | A53-attributed |
|---|---|---|---|---|---|
| p1 processes | 0 | 66.16 rps | 0.00 / 0.00 | no | no |
| p1 processes | 1 | 65.95 rps | 0.00 / 0.00 | no | no |
| p1 processes | 2 | 65.21 rps | 0.00 / 0.00 | no | no |
| p1 threads | 0 | 50.57 rps | **1.00 / 1.00** | yes | yes |
| p1 threads | 1 | 55.45 rps | 0.015 / **0.685** | yes | yes |
| p1 threads | 2 | 50.66 rps | **1.00 / 1.00** | yes | yes |
| p2 threads | 0 | 50.60 rps | **1.00 / 1.00** | yes | yes |
| p2 threads | 1 | 55.04 rps | 0.00 / **0.51** | yes | yes |
| p2 threads | 2 | 54.05 rps | **0.655** / 0.00 | yes | yes |
| p2 processes | 0 | 66.42 rps | 0.00 / 0.00 | no | no |
| p2 processes | 1 | 57.54 rps | 0.00 / **0.54** | yes | yes |
| p2 processes | 2 | 66.23 rps | 0.00 / 0.00 | no | no |

The one slow processes-mode repeat (p2 repeat 1, 57.54 rps) is the case that
makes P1 informative rather than a restatement of the mode: processes mode is
not intrinsically fast, it is fast *when EAS leaves it on the A72s*, and the
one time it did not, that repeat went slow exactly as the rule predicts.

A dose-response is visible, though no rule governs it: both contexts fully on
A53 gives 50.6 rps, one context about half the time on A53 gives 54.1–55.4 rps,
and no A53 exposure gives 65.2–66.4 rps.

## All five arms

Per-repeat throughput (rps), in repeat order, with the maximum `a53_fraction`
over the arm's contexts and repeats.

| Invocation | arm1 core0 | arm2 core1 | arm3 core0+core1 | arm4 mask 0_1 | arm5 control 0+0 |
|---|---|---|---|---|---|
| p1 processes | 36.2/36.3/35.7 (0.00) | 36.1/36.1/36.2 (0.00) | 66.2/65.9/65.2 (0.00) | 41.2/41.9/40.7 (0.01) | 48.8/48.8/48.8 (0.00) |
| p1 threads | 36.3/**27.8**/35.9 (1.00) | **28.3**/36.4/36.1 (1.00) | 50.6/55.4/50.7 (1.00) | 32.9/37.8/42.3 (0.64) | 48.7/48.5/48.5 (1.00) |
| p2 processes | 36.1/36.2/36.1 (0.00) | 36.0/35.8/36.3 (0.00) | 66.4/**57.5**/66.2 (0.54) | 41.0/40.5/**30.3** (1.00) | 48.7/48.7/48.7 (0.00) |
| p2 threads | 35.7/**28.4**/36.2 (1.00) | 35.6/**28.4**/36.2 (1.00) | 50.6/55.0/54.1 (1.00) | 41.5/40.3/39.9 (0.02) | 48.4/48.7/48.4 (1.00) |

Two things to read from this table, neither carrying a registered rule:

- **The single-context arms show the same effect.** arm1 and arm2 run ~36 rps
  when the context stays on the A72s and **27.8–28.4 rps** when it is placed
  on an A53 — a ~22% drop on one context, consistent with #24's ~7.5 ms
  per-call A53 penalty.
- **The same-core control is insensitive to everything.** arm5 holds
  48.4–48.8 rps across all four invocations and both modes, including the
  thread-mode invocations where its contexts were seen on A53 CPUs. Requests
  to one core serialize below the placement effect, which is what makes it a
  usable control.

Separate-vs-control ratio (arm3 median / arm5 median), the comparison #17 and
#25 reported:

| Invocation | Ratio | Reference |
|---|---|---|
| p1 processes | ×1.352 | #25 *pinned* threads ×1.368–1.399 |
| p2 processes | ×1.359 | " |
| p1 threads | ×1.044 | #17 *unpinned* threads ×1.156 / ×1.139 |
| p2 threads | ×1.116 | " |

Unpinned thread mode reproduces #17's low ratio (slightly lower still), and
processes mode reaches nearly the pinned ratio. Both sides of #25's puzzle
appear in one run, with placement recorded for every request.

## Placement and frequencies (descriptive; no registered rule)

Over arm-3's 1200 requests per invocation:

| Invocation | requests seen on A53 | A53 CPU freq | A72 CPU freq (median) |
|---|---|---|---|
| p1 threads | 937 / 1200 | 2016 MHz (its maximum) | 2208 MHz |
| p2 threads | 631 / 1200 | 2016 MHz | 2208 MHz |
| p1 processes | 0 / 1200 | — | 2208 MHz |
| p2 processes | 107 / 1200 | 2016 MHz | 2208 MHz |

**DDR read 2736 MHz before every arm-3 request of all four invocations, and
the NPU 950 MHz.** That matters for attribution: the other known route into
the slow mode is a low DDR level (#41, +7.0–7.3 ms per call at 1320 MHz), and
it was absent here. The A53-placed contexts were also at the A53 cluster's
*maximum* frequency, so they were not merely downclocked — they were on slower
cores. Nothing here is a frequency *control*; these are observations.

## Interpretation

1. **#17's slow thread-mode repeats are attributed to A53 placement.** P1 holds
   in every invocation, the dose-response runs the right way, and the two
   competing explanations are excluded or absent: DDR sat at its maximum
   throughout, and the same-core control was unmoved. Per the pre-registered
   interpretation, #18's interpretation 1 stays qualified exactly as #25 wrote
   it.
2. **EAS treats the two modes differently** (P3): 6 of 6 thread-mode arm-3
   repeats were A53-attributed against 1 of 6 in processes mode. The *why* is
   not measured — this run records placement outcomes, not the scheduler's
   utilization signals — so it stays the open question the issue named.
3. **The residual interpreter effect cannot be measured unpinned.** P2's FAIL
   is an evidence gap, **not** evidence against a residual effect: with no
   clean thread-mode arm-3 repeat in either pass, the ratio is undefined. #25's
   pinned ×1.024 / ×1.035 remains the only estimate of that residual, and
   measuring it requires pinning. The pre-registration anticipated this
   outcome by declaring missing evidence a FAIL rather than letting a partial
   comparison stand.
4. **Probe overhead did not blur the classification.** The registered 60.0 rps
   threshold sits between the two observed bands with wide margins — slow
   repeats reached at most 57.5 rps and clean repeats no less than 65.2 rps —
   so the per-request placement reads did not push any repeat across the line.

## Deviations and disclosures

- **Tooling smoke** (allowed and pre-registered as not data): both modes at
  5 warm-up + 20 requests × 1 repeat, 22:04:08–22:04:30Z, 21.6 s total,
  `SMOKE_DONE`. It confirmed the engine path on the board — 140 rows per mode,
  all eight placement fields present on every row, `record_placement: true`,
  `cpus_requested: null`. Its throughputs are not evidence and are not reported
  here. **It forced no tooling change**, so nothing was committed between it
  and `run-all`.
- **The run executed at f3c6d4d, a later commit than the pre-registration's
  6e2d4de.** The pre-registration permits "a later main commit that changes
  none of the registered scripts"; `git diff --name-only 6e2d4de..f3c6d4d`
  touches no registered script (`multicontext_experiment.py`,
  `multicontext_placement_board.sh`, `multicontext_placement_analyze.py`,
  `benchmark.py`), only the FNB58 energy work, CHANGELOG and README.
- **The no-connection window was honored.** `run-all` started 22:04:55Z and
  logged `DONE` at 22:15:35Z; the first connection afterwards was at 22:28Z.
  Nothing connected to the board between the start and the computed end, and
  no `status` poll was run during the run. (This is the rule #41's run
  violated; it was not violated here.)
- **Background condition applied as registered**, unlike #41's run: the user
  audio units were stopped for the whole run and held by one keeper ssh
  session, then restored afterwards. The greeter's PipeWire pair kept running,
  as registered. Governors were left uncontrolled.
- **The report's per-arm `slow` flag is meaningless outside arm 3.** The
  registered 60.0 rps threshold is defined only for arm-3 repeats, but the
  analyzer stamps the same field on every arm, so single-context arms appear
  as `slow: true` at their normal ~36 rps. Only the arm-3 rows carry the
  registered speed class.
- **No invocation failed and nothing was re-run.** The pre-registration allows
  no re-run within itself; none was needed.

## Coverage — NOT measured

- Device-side core execution or timestamps, and the accepted core mask (G0):
  **NOT measured** — masks are requested values.
- NPU execution time: **NOT measured**; latencies are synchronous call wall
  time.
- CPU migration *inside* a call: not observed. Placement is read before and
  after each call, outside the timed interval, so a migration between those
  reads would be invisible.
- **Why EAS places a context where it does:** NOT measured. This run records
  outcomes only; the scheduler's utilization signals and decisions are not
  instrumented.
- The residual interpreter effect unpinned: **not measurable in this design**
  (P2, above). GIL hold/release: not measured, and not applicable in processes
  mode.
- Energy, power and thermal state: **NOT measured**.
- Frequencies were observed, never set; the arm4 mask arm's internal behaviour
  carries no registered rule.

## Provenance

- **Code:** `main` at f3c6d4d on the board (synced by git bundle over scp),
  tracked tree clean for all 4 invocations; `git_dirty: false` recorded by
  each.
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`, one boot (2026-10-30 16:34:34 UTC). 1-minute load
  average 0.19 before the run. Governors uncontrolled, as registered.
- **Model and runtime:** `artifacts/resnet50_rk3576.rknn` SHA256
  `0f754bf5…df120`, input `e912d821…a394c`, reference `d1ea19f0…c405e`,
  atol 0.06 / rtol 0 — all equal to the values the analyzer pins. librknnrt
  2.3.2 at `/usr/lib/librknnrt.so` SHA256 `d31fc19c…738e8`, uniform across
  every context of every invocation.
- **Registered integrity (V), all 4 invocations:** `all_correct` true; exactly
  4200 requests each (7 contexts × 200 × 3); unpinned
  (`cpus_requested: null`); `record_placement: true`; every row carrying all
  eight placement fields with `cpu_before`/`cpu_after` in 0–7; artifacts and
  runtime equal to the registered values; protocol (30, 200, 3, 0.06, 0.0);
  21 workers on `CLOCK_MONOTONIC` in each processes-mode invocation.
- **Schedule as executed** (`run-all`, 30 s settle before each invocation):
  p1 processes seed 44011 → p1 threads 44010 → p2 threads 44020 → p2 processes
  44021, matching the pre-registered order and seeds.
- **Evidence:** gitignored, pulled to the host.
  `results_board_multicontext_placement_runs/` — `schedule.txt`, per
  invocation `run.json` and `requests.jsonl` (per-request placement and
  frequencies) plus its log, and `report.json`;
  `results_board_multicontext_placement/progress.log` and the smoke.
- **Analysis:** `scripts/multicontext_placement_analyze.py` (stdlib), run in
  the pinned container `rkbase:latest`
  (`sha256:ecd5df33c90a6100f1220d223432ee0c8239dd2f8d2ad71b6230ca11835c4a00`,
  linux/amd64).
