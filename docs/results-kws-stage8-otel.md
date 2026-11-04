# KWS Stage 8 — OpenTelemetry export, exact on board evidence (issue #3)

Stage 8 of the wake-word roadmap (`docs/design-wake-word-slice.md`, row 8) has one
decisive measurement: **"Traces reconstruct per-request stage timelines that match
the JSONL evidence exactly."** It is met.

One board run of the streaming pipeline produced 16,568 decision windows. Exported
as OTLP traces, **all 16,568 reconstruct exactly**: every stage boundary,
acquisition and decision instant, end sample and decision matches `windows.jsonl`
to the nanosecond, and every span's epoch time equals its monotonic time plus the
run's one declared offset. Re-exporting gives a byte-identical file.

**Labels.** This is a fidelity result about the export path, not a performance
measurement. The latencies below are descriptive, from one run, and are not
compared with any earlier stage. Energy at every boundary: NOT measured.

## How it was built (PRs #90, #91)

| Piece | What |
|---|---|
| `live_eval.py` (#90) | each window records `stage_bounds_ns`: the six `CLOCK_MONOTONIC` instants behind its five stage durations (ring, preprocess, MFCC, inference, postprocess). Each run records `epoch_offset` = `time.time_ns()` − `CLOCK_MONOTONIC`, sampled at start and end, each sample bracketed by two monotonic reads. `--mode run` refuses unless `perf_counter` and `monotonic` are one clock |
| `scripts/otel_export.py` (#91) | `export`: one trace per window — root span `window` [acquire, decision], one child per stage — built from `opentelemetry-proto` 1.27.0 messages, serialized as OTLP/JSON (hex ids, integer enums). Epoch times are monotonic + the declared offset; monotonic bounds ride on every span as attributes; the trace resource carries the run's full provenance. IDs derive from the evidence, so output is deterministic. `verify`: parses back through the proto schema and requires exact reconstruction |
| Refusal | runs recorded before #90 have neither stage instants nor an epoch offset, and are refused rather than exported with invented timing |

## The run

- **Board:** Radxa ROCK 4D (RK3576), boot 2026-11-03 01:28:08, repository at
  `2edef80` (clean, synced by git bundle). No session was running.
- **Source:** digital injection of Stage 4's pinned evaluation stream through the
  same capture path as Stage 4b (`live_eval.py --cpus 4-7 --mode run --backend rknn
  --source wav --stream eval`), 2026-11-04 20:07:07Z–20:18:11Z.
- **Integrity:** 33,184 frames, 16,568 windows, **0 capture events**; every window
  carries `stage_bounds_ns`.
- **Decisions: 175** — Stage 4's 158 hits + 17 false activations, the same total
  Stage 4b's injection reproduced bit for bit.
- **Epoch offset:** start ±159 ns, end ±160 ns, the two estimates **1 ns apart**:
  no measurable drift between wall clock and `CLOCK_MONOTONIC` over the run. The
  export uses the start sample.

## Acceptance

| Check | Result |
|---|---|
| Windows exported | 16,568 traces, 99,408 spans (one root + five stages each) |
| **Windows reconstructed exactly** (`verify`) | **16,568 / 16,568**, 0 problems |
| Every span: epoch time = monotonic + declared offset | holds (checked by `verify`) |
| Re-export byte-identical | yes: SHA256 `e1842dd5…` twice |
| OTLP/JSON parses back through the `opentelemetry-proto` schema | yes |

**Stage medians, read from the exported spans and from the JSONL** — equal to the
displayed precision in every row, as exact reconstruction implies:

| Span | Median from spans | Median from `windows.jsonl` |
|---|---|---|
| window (acquire → decision) | 5012.75 µs | 5012.75 µs (`acq_to_decision_us`) |
| ring | 24.63 µs | 24.63 µs |
| preprocess | 299.81 µs | 299.81 µs |
| mfcc | 2831.28 µs | 2831.28 µs |
| inference | 1280.49 µs | 1280.49 µs |
| postprocess | 350.34 µs | 350.34 µs |

No window was silent (peak 0), so no stage span had zero length in this run; the
zero-length case is covered by the unit tests.

## Scope and limits

- **No pre-registration.** This is a deterministic fidelity check of an export
  path against its own source evidence, with a binary acceptance fixed in the
  roadmap before any of this work, not a measured quantity with an uncertain
  outcome. The run's latencies are reported descriptively and claim nothing.
- **The epoch mapping is a declared constant,** not a clock synchronization: span
  epoch times are as good as one bracketed sample (±159 ns) and are labeled so on
  the trace resource. All verification is done in the monotonic domain.
- **Spans are host-observed stage boundaries.** The `inference` span is the
  synchronous call's wall time on the A72, never NPU execution time; no device
  event is recorded or implied.
- **Traces only.** OpenTelemetry metrics and logs are not exported, and no
  collector runs: OTLP/JSON files, as chosen.

## Coverage — NOT measured

- **Energy: NOT measured** at any boundary in this stage.
- **NPU execution time and device timestamps: NOT measured** (none exposed).
- **Runs before #90: NOT exportable** exactly, by design.
- **Stage 7 (a second target) and boundaries 1–2:** still open, both
  hardware-gated; #3 stays open for them.

## Provenance

- **Code:** board and host at `2edef80` (#90 `e662097`, #91 `2edef80`), clean.
- **Container (export/verify):** `rkbase:latest`
  `sha256:4905c58643177afb71cff5d7669c3f8872e6821e2481e6342694e613c3874a48`
  (adds `opentelemetry-proto==1.27.0`; the previous image is kept as
  `rkbase:pre-otel-ecd5df33`).
- **Model and runtime:** `kws_logits_rk3576.rknn` `d8f1bd2e…`; librknnrt 2.3.2
  `d31fc19c…`; capture binary `4efda832…`; detector parameters `2c277491…`;
  evaluation stream `ef9c37f1…`.
- **Evidence** (gitignored, on the host): `results_board_kws_stage8_inject/` —
  `live_run.json`, `windows.jsonl` (`f209b210…`), `frames.jsonl`, `events.jsonl`,
  `capture_meta.json`, the run log, `otlp_traces.json` (`e1842dd5…`, 85 MB) and
  `verify.json`. The saved audio is not kept (none was requested).
