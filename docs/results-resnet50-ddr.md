# ResNet50 DDR dmc level — 2026-10-29 (issue #41)

Pre-registered in `docs/preregistration-resnet50-ddr.md` (commit 938c195,
merged before any measured run). The board ran detached from 19:44:14Z to
19:49:33Z: 6 invocations (3 arms × 2 seeded passes), each 30 warm-up + 200
measured calls × 3 runs, 3600 measured calls in all. Every invocation
recorded `git_commit` 938c195 with a clean tracked tree, passed the
independent recomputation, held its dmc pin on every call, and was valid as
registered.

`inference_us` is synchronous `RKNNLite.inference` **call wall time**, not NPU
execution time. The DDR level is the devfreq `cur_freq`, read just before and
just after each timed call, outside it. Energy, power and thermal state are
NOT measured.

## Headline

**The DDR level is a second, causal route into the ~33.5 ms range on an A72.**
With the submitting process pinned to the A72 at 2208 MHz (`performance`),
pinning `dmc` at 1320 MHz puts the call at 33.46 / 33.26 ms; pinning it at
2736 MHz, 26.43 / 25.94 ms (pass 1 / pass 2 medians). The manipulation adds
7.03 / 7.31 ms per call. The `dmc_ondemand` control matches the high pin
(26.17 / 26.16 ms) with DDR read at 2736 MHz before 100% of its calls, so the
apparatus itself does not disturb the #24 baseline. All five registered
predictions PASS in both passes; `question_answered` holds with
`ddr_second_route: true`.

#24's association — 22 cold-start calls at 33–36 ms before the DDR ramp — is
now a demonstrated cause.

| Arm | dmc pin | Median (p1 / p2) | p5–p95 (p1) | Bimodal (p1 / p2) | DDR before call | Calls ≥ 30 ms (p1 / p2) |
|---|---|---|---|---|---|---|
| D1320 | 1320 MHz | 33.46 / 33.26 ms | 32.37–34.69 | no / no | 1320 MHz, every call | 600 / 600 |
| D2736 | 2736 MHz | 26.43 / 25.94 ms | 25.64–27.86 | no / no | 2736 MHz, every call | 2 / 0 |
| DO | none (control) | 26.17 / 26.16 ms | 25.61–27.54 | no / no | 2736 MHz, every call | 1 / 1 |

Run medians (3 per invocation) span 25.78–26.55 ms across the four high-DDR
invocations and 33.05–33.52 ms for both D1320 invocations. The handful of
high-DDR calls over 30 ms are isolated tail calls (worst 30.36 ms), not a
mode. All 3600 outputs had max_abs_error 0.020383 (as in #17/#24), within
atol 0.06.

## Predictions

| | Rule (pre-registered) | Pass 1 | Pass 2 | Result |
|---|---|---|---|---|
| P1 | median(D1320) − median(D2736) ≥ 3 ms | Δ 7.03 ms | Δ 7.31 ms | **PASS** |
| P2 | neither pinned arm bimodal | Δ 1.22 / 1.26 ms (D1320 / D2736) | Δ 1.43 / 1.13 ms | **PASS** |
| P3 | median(D1320) ≥ 30 ms > median(D2736) | 33.46 ≥ 30 > 26.43 | 33.26 ≥ 30 > 25.94 | **PASS** |
| P4 | DO: ≥ 95% of calls at DDR 2736 MHz, median < 30 ms | share 1.00, 26.17 ms | share 1.00, 26.16 ms | **PASS** |
| P5 | every arm: ≥ 99% of calls with the A72 policy at 2208 MHz | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | **PASS** |

Δ in P2 is the difference of the two-medians split's side medians (the #24
rule, unchanged: bimodal iff Δ ≥ 3 ms with an empty valley). The closing rule
(`question_answered`) holds: all six invocations valid, P1 and P3 PASS in
both passes.

## Per-call placement and frequency

- **Placement held:** every one of the 3600 calls ran a72@2208000 —
  submitting thread on the A72 cluster with `policy4` reading its maximum.
  The `performance` governor removed #24's rare one-sample `ondemand` dips,
  as intended.
- **DDR:** in the pinned arms, `ddr_hz_before` and `ddr_hz_after` equalled
  the pin on every call (the registered pin-held validity rule). In the
  control, DDR read 2736 MHz before all 600 calls of both passes — the warm
  `dmc_ondemand` behaviour #24 observed, reproduced under the restored
  original min/max.
- **NPU:** 950 MHz before every call in every arm.

**Derived, not measured:** under a model where only a memory-bound component
of the call scales with 1 / f_DDR, the two pinned levels put that component
at ~6.6–6.8 ms per call at 2736 MHz (and the A72 call's remainder at
~19.5 ms). This is an estimate from two points, not an observation; it is
larger than #24's ~3.7 ms CPU-frequency-scaled estimate, consistent with the
two models scaling different parts of the host work.

## Interpretation

1. **DDR at 1320 MHz alone reproduces the slow mode on an A72.** The effect
   is a clean level shift: both pinned arms are unimodal, 7.0–7.3 ms apart,
   each tight (p5–p95 within ~2.3 ms). #41's question is answered; the
   ~33.5 ms range is reachable by either A53 placement (#24) or a low DDR
   level on an A72 — two routes to nearly the same call time (+7.5 ms and
   +7.0–7.3 ms over the A72 baseline).
2. **This does not re-decide #17.** #17's slow repeats remain
   placement-favoured (#24: its 1 Hz sampler read DDR 2736 MHz throughout
   the slow invocation). This run shows the DDR route is possible, not that
   #17 took it.
3. **Context for #20 (STREAM co-run):** a DDR drop to 1320 MHz costs an
   A72-submitted call ~7 ms, now under manipulation rather than association.
   Where CPU-side traffic moves `dmc_ondemand`, this bounds what the DDR
   level itself can contribute to a co-run slowdown.
4. **The control validates the apparatus.** DO ran with the saved original
   min/max restored and matched D2736 within 0.3 ms, so writing the sysfs
   files does not itself perturb the measurement.

## Deviations and disclosures

- **Tooling smoke** (allowed, disclosed in the pre-registration): one smoke
  ran at 19:42:22Z, before `run-all` at 19:44:14Z. `SUDO_OK` and `SMOKE_DONE`
  with the restore verified. It caused no tooling change; nothing was
  committed between the smoke and the run.
- **Audio daemons were not stopped.** The pre-registration's background
  condition (user audio units stopped, held by a keeper session, the #24
  background) was not applied: the run was launched from the host without
  `audio-stop`, and PipeWire/WirePlumber user units were active throughout.
  The registered validity rules do not test audio state, so the runs stay
  valid as registered; the background differs from #24's. No audio-correlated
  disturbance is visible in the data (P5 share 1.00 everywhere; the pinned
  arms' spreads match #24's).
- **The no-connection window was not kept.** Two violations of "nobody
  connects between the start and the computed end":
  - the launching host session reconnected ~5 s after start for a status
    check (`ps`, `ls`, two sysfs reads) — during the first arm's 30 s settle,
    before any measured call of the run;
  - one interactive user ssh session (opened 19:36Z, before the run) stayed
    logged in throughout. Its activity during the window is not recorded.
- **Power event earlier the same day.** The board lost power on 2026-10-29
  (power LED off, cause not established) and cold-booted at 18:36:45 local.
  The run happened entirely within that single subsequent boot, as
  registered. The unexplained power drop is a standing environmental caveat
  for unattended runs on this bench.
- **No measured run failed; nothing was re-run.**

## Coverage — NOT measured

- **NPU execution time on the device: NOT measured.** `inference_us` is call
  wall time.
- DDR bandwidth (bytes/s): NOT measured (#20 measures STREAM-reported
  CPU-side bandwidth and the co-run interaction).
- Energy and power: NOT measured. Thermal state: NOT measured.
- Thread migration inside a call: not observed (bracketing reads only; no
  CPU change was seen between them).
- The 534 and 1968 MHz dmc levels: not pinned, no prediction.
- A53 behaviour under a pinned dmc: not measured (all arms A72-pinned).
- Why `dmc_ondemand` holds 2736 MHz under this load (the governor's input
  signal): not measured; only its `cur_freq` is read.

## Provenance

- **Code:** main at 938c195 on the board (synced by git bundle), tracked tree
  clean for all 6 invocations.
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`, one boot (2026-10-29 18:36:45 local).
  - Governors: `performance` (A72 CPU, set by the run, restored),
    `dmc_ondemand` (DDR, min/max pinned per arm, restored),
    `rknpu_ondemand` (NPU, untouched).
  - 1-minute load average at each invocation's start: 0.09–0.44.
- **Model and runtime:** `artifacts/resnet50_rk3576.rknn` SHA256
  `0f754bf5…df120`, input `e912d821…a394c`, reference `d1ea19f0…c405e`,
  tolerance basis `6f340045…fc892` (atol 0.06, rtol 0). librknnrt 2.3.2 at
  `/usr/lib/librknnrt.so`, SHA256 `d31fc19c…738e8`; RKNN-Toolkit-Lite2 2.3.2,
  Python 3.11.2; core mask 0 requested. Timing via `time.perf_counter_ns`
  (`CLOCK_MONOTONIC`).
- **Evidence:** gitignored, pulled to the host.
  - `results_board_rn50_ddr_runs/`: `schedule.txt`; per invocation
    `rknn_summary.json` (placement recorded, cpufreq snapshots),
    `rknn_samples.jsonl` (per-call placement, CPU/DDR/NPU frequencies),
    `dmc_pre.json` / `dmc_post.json`, residency snapshots and delta, and the
    arm log; plus `report.json`.
  - `results_board_rn50_ddr/`: progress log, the smoke, and the saved
    original sysfs values.
- **Analysis:** `scripts/resnet50_ddr_analyze.py` (stdlib), run in the pinned
  container. `recompute_summary.py` passes on all 6 invocations.
