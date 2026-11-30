# RK3576 Measurement Harness — Project Conventions

Minimal, reproducible AIoT inference measurement baseline for a Radxa ROCK 4D
(RK3576, 6 GB, hw rev 1.1). Objective: trustworthy measured baseline with explicit
coverage and uncertainty — **not** performance optimization.

## Ground rules

- Python-first; C++ backend extension point is the `OrtBackend`/`RknnBackend`
  class interface in `scripts/benchmark.py` (constructor takes model path;
  `infer(x) -> ndarray` for single-output models, which raises on several;
  `infer_all(x)` -> every output in order with shape; `close()`). The engine
  interface around it is `docs/design-engine-interface.md` (`scripts/engine.py`).
- All host execution happens inside the pinned Ubuntu 22.04 `linux/amd64`
  container (`make build`). Never benchmark on bare macOS.
- Pinned dependencies only (`requirements.txt`); version bumps are deliberate commits.
- Never label synchronous inference-call wall time as accelerator execution time.
- Never infer RK3576 performance from host CPU measurements.
- Never commit: credentials, `.env`, model binaries (`*.onnx`, `*.rknn`, `*.npy`),
  `artifacts/`, raw `results*/` outputs. Summaries belong in `docs/`.
- Measurement defaults: 30 warm-up, 200 measured iterations, 3 runs per invocation,
  plus one independent repeat invocation. Timing via `time.perf_counter_ns`.
- Every summary must carry provenance: git commit + dirty flag, container image,
  runtime versions, model/input/reference SHA256, and the coverage map that marks
  unmeasured quantities as `NOT measured`.

## Acceptance gates

- **G1** Docker environment builds (`make build`).
- **G2** ONNX model generation + validation succeed (`make model`).
- **G3** Host inference output matches stored reference within tolerance.
- **G4** Three independent timing runs produce raw sample evidence (JSONL).
- **G5** Results include provenance, coverage, and uncertainty documentation.
- **G6** GitHub repo exists with committed sources.
- **G7** (optional, non-blocking) RKNN conversion for rk3576 succeeds.
- **B1–B3** Board gates — see `docs/board-checklist.md`.

## Workflow

- `make validate` before every commit (static checks; no heavy deps needed).
- Board access goes through `scripts/board.sh` (Make: `board-up`, `board-wait`,
  `board-busy`, `board-sync REF=...`, `board-run CMD='...'`). The address is set
  only in `configs/board.env`; never retype it, and never hand-write reboot-wait
  loops or `git bundle` + `scp` syncs. The board is shared: `make board-busy`
  (exit 0 = another job holds it) before any measured session. No ssh at all,
  these commands included, inside a measured window.
- Real gates require real execution: G2–G4 claims must come from container runs,
  not syntax checks.
