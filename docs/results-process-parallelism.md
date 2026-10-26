# Process-level core-pinning control — 2026-10-22 (issue #18)

Question (hypothesis 4 in `docs/results-multicontext.md`): is the weak
two-context scaling of the thread-based experiments caused by the shared
Python interpreter (GIL), or does the serialization live in the
runtime/driver? Here every NPU context runs in its **own process**, so no
interpreter is shared. All quantities are host-observed. Core masks are
requested values only.

**Answer, ResNet50:** two processes on separate requested cores clearly
outscale the same-core control. That holds both with the vendor C binary
(no Python at all; **1.73×** the control) and with two Python processes
(**1.42×**). Threads in one interpreter reached only 1.14–1.16×. So the
thread experiment's ceiling was mostly our Python threading path, which
matches the issue's second outcome: the engine needs a multi-process mode.
Requests on **one** requested core serialize below Python: with the vendor
binary, two same-core processes gain only 1.03× and per-call `rknn_run` time
doubles.

**Answer, tiny CNN:** process isolation removes the thread ceiling (1.10–1.13×
becomes 1.6–1.75× with Python processes, ~2× with the vendor binary). But
separate cores and the same-core control scale **equally** in both engines.
The bottleneck is per-call host work, not NPU-core occupancy, so this model
cannot show a core-level effect at all.

## Setup

- Board: ROCK 4D (RK3576, 2 NPU cores), kernel 6.1.84-13-rk2410-nocsf,
  driver 0.9.8, rknn-toolkit-lite2 2.3.2, NumPy 1.26.4, Python 3.11.2.
  No stray benchmark processes before the first invocation. The 8
  invocations ran back-to-back in one detached script (loadavg ≤ 1.9 at each
  start).
- Driver: `scripts/process_parallel_experiment.py`. Orchestration and
  analysis are stdlib-only. Arms: `p1_core0` (one process @ core 0, the
  baseline), `p2_core0_core1` (two concurrent processes @ cores 0 and 1), and
  `p2_core0_core0_control` (two concurrent processes, both @ core 0).
  Each invocation runs 3 repeats in randomized order (seeds 20261022 and
  20261023 for the two independent invocations per model and engine).
  Every process in an arm gets the same request count.
- Models (same artifacts as the thread experiments):
  `small_cnn_rk3576.rknn` SHA256 `327a5216…7489d3` and
  `resnet50_rk3576.rknn` SHA256 `0f754bf5…6b120`.
- Two engines, kept in **separate namespaces**:

| | vendor engine | python engine |
|---|---|---|
| Process | unmodified `rknn_benchmark` (C++) | `python … --worker`, own interpreter + RKNNLite context |
| Per call | `rknn_run()` only; zero-filled uint8 NHWC input set **once** before the loop; no output fetch | `RKNNLite.inference()` (input transfer, NCHW→NHWC, output fetch), the exact loop of `multicontext_experiment.worker` |
| Warm-up | 5 (hard-coded in the binary) | 30 |
| Measured | 30000 loops (tiny CNN), 200 (ResNet50) | 200 requests |
| Start | processes spawned back-to-back (the binary cannot be paused before its loop) | workers load + warm up, report READY, block until the orchestrator writes GO to each stdin |
| Window start | host arrival of the `Begin perf ...` line | first request submit |
| Completion time | host arrival of each line-buffered (`stdbuf -oL`) output line | host `perf_counter_ns` after each call |
| Correctness | **NOT checked** (zero input, no reference) | every request validated (tiny CNN atol 2e-3 / rtol 0.05; ResNet50 atol 0.06 / rtol 0); all 12000 passed |
| Self-reported | per-call `rknn_run` ms (gettimeofday, printed at 10 µs resolution): `vendor_self_reported` namespace | none |

All throughput windows use host `CLOCK_MONOTONIC` (`perf_counter_ns`).
Each Python worker asserts this, so timestamps from different processes
share one namespace. The vendor binary's self-reported times are
reported separately and never subtracted from host timestamps.

The **headline throughput** counts completions inside the window where
*every* process of the arm was in its measured loop (`all_active`). Union-
window throughput is also recorded. The all-active window covered
≥ 0.99 of the union in every execution except two cases: the vendor tiny-CNN
separate-cores arm (0.75–0.98; one process finishes first, see
interpretation 5) and one python slow-mode repeat (0.80).

## Vendor binary provenance

- Source: airockchip/rknn-toolkit2 tag v2.3.2 (commit
  `42aa1d426c0a9e0869b6374edba009f7208a1926`),
  `rknpu2/examples/rknn_benchmark`. `rknn_benchmark.cpp` unmodified (SHA256
  `d0d6dabe…c58589e`). Built with the vendor CMakeLists.txt.
- Built by `make rknn-benchmark` (`scripts/build_rknn_benchmark.sh`). The board
  has gcc but no C++ compiler and no sudo, so the build runs natively in
  an arm64 Debian bookworm container (`debian@sha256:854dd8ab…ef9f61`, run
  under QEMU): g++ 12.2.0, cmake 3.25.1, glibc 2.36 (same as the board).
  Binary SHA256 `abdf4ced3d68f09c30acfa2ed9e2a673a0e6d13a3732de3a22424399c09af2da`,
  checked against its build provenance before every invocation.
- Linked against the vendor `aarch64/librknnrt.so` v2.3.2, SHA256
  `d31fc19c…c738e8`. That is byte-identical to the board's
  `/usr/lib/librknnrt.so`.
- **Runtime-resolution trap (new finding).** By default the dynamic loader
  resolves `librknnrt.so` to `/lib/aarch64-linux-gnu/librknnrt.so` →
  `librknnrt.so.2.3.0` (package `rknpu2-rk3588`, SHA256 `cf6ea624…5a806b`),
  **not** the 2.3.2 runtime RKNNLite hard-loads from `/usr/lib`. The driver
  therefore runs the binary with `LD_LIBRARY_PATH=/usr/lib`. It reads every
  process's `/proc/<pid>/maps` during its measured loop and aborts unless
  all processes mapped the same library. All 120 vendor and python processes
  mapped `/usr/lib/librknnrt.so` (2.3.2, `d31fc19c…`). The binary's own
  banner agrees: `rknnrt version: 2.3.2 … driver version: 0.9.8`.
- The vendor source ignores the return value of `rknn_set_core_mask`, and
  masks are requested values in any case (G0).

## Results — ResNet50 (median of 3 repeats; per-repeat range)

| Arm | vendor inv. 1 | vendor inv. 2 | python inv. 1 | python inv. 2 | threads (#17) inv. 1 / 2 |
|---|---|---|---|---|---|
| 1 proc @ core 0 | 43.3 (43.3–43.8) | 43.4 (42.8–43.5) | 37.4 (36.9–37.5) | 37.3 (29.2–37.3) | 36.95 / 29.83 |
| 2 proc @ cores 0+1 | **77.5 (76.0–77.6)** | **77.7 (77.2–78.2)** | **68.0 (67.6–68.4)** | **68.2 (61.2–68.2)** | 55.10 / 55.05 |
| 2 proc @ core 0 (control) | 44.9 (44.3–44.9) | 44.8 (44.7–44.8) | 48.0 (47.9–48.0) | 48.1 (47.8–48.2) | 47.65 / 48.35 |

Throughput in requests/s. Per-call times, median per arm:

| Arm | vendor `rknn_run` (vendor ns, ms) | python host call p50 (ms) |
|---|---|---|
| 1 proc @ core 0 | 23.06 / 22.99 | 26.4 / 26.2 |
| 2 proc @ cores 0+1 | 25.72 / 25.64 | 28.9 / 28.8 |
| 2 proc @ core 0 (control) | 44.50 / 44.60 | 40.9 / 40.9 |

**The finding (separate cores vs same-core control):** vendor 1.73× / 1.74×
(slowest separate repeat 76.0 vs fastest control 44.9 → 1.69×); python
processes 1.42× / 1.42× (worst case 1.27×, the slow-mode repeat noted
below). Per-repeat ranges do not overlap in any invocation. Scaling vs one
process: vendor separate 1.79× / 1.79×, control 1.04× / 1.03×; python
separate 1.82× / 1.83×, control 1.29× / 1.29×.

## Results — tiny CNN (median of 3 repeats; per-repeat range)

| Arm | vendor inv. 1 | vendor inv. 2 | python inv. 1 | python inv. 2 | threads (#13) |
|---|---|---|---|---|---|
| 1 proc @ core 0 | 11403 (8806–13903) | 11570 (8173–13544) | 935 (927–938) | 1004 (994–1016) | 942.7 |
| 2 proc @ cores 0+1 | 23847 (22099–24547) | 22927 (20968–23976) | 1621 (1613–1648) | 1620 (1594–1621) | 1069.1 |
| 2 proc @ core 0 (control) | 22041 (21304–24128) | 24245 (22989–24265) | 1637 (1607–1647) | 1623 (1614–1651) | 1033.8 |

Separate vs control: vendor 1.08× / 0.95×, python 0.99× / 1.00×. Ranges
overlap in every invocation. Scaling vs one process: vendor 2.09× / 1.98×
(separate) and 1.93× / 2.10× (control); python 1.73× / 1.61× and
1.75× / 1.62×. Threads reached 1.13× and 1.10×.
Self-reported `rknn_run` is ~0.08 ms per call in every vendor arm (10 µs
print resolution). The Python call takes ~1.0 ms single-process and ~1.2 ms
with two processes.

## Interpretation (hedged, per handoff discipline)

1. **The thread-based ceiling was mostly the shared interpreter.** Same
   model, same RKNNLite call, same validation: moving the two contexts into
   separate processes raises ResNet50 separate-cores throughput from 55 to 68
   rps, and tiny-CNN two-context throughput from ~1050 to ~1620 rps. The
   same-core ResNet50 control stays at ~48 rps either way, so that ceiling
   is not GIL-bound. GIL hold/release was not measured directly. "Shared
   interpreter" is the varied factor, and the GIL is its most likely
   component. **Qualified for ResNet50 by #25 (2026-10-26 section below):**
   pinned to the A72 cluster, thread mode reaches 63–67 rps, ×1.37–1.40 over
   the control and within ~3% of processes. The 55 rps comparison point was
   #17's slow repeats, which fit A53 placement (#24). The tiny-CNN gap was not
   re-measured.
2. **Same-core requests serialize below Python (ResNet50).** With no Python
   at all, two processes requesting core 0 get 1.03–1.04× of one process,
   and each `rknn_run` takes 44.5 ms instead of 23.0 ms. That is
   effectively strict alternation in the runtime/driver/device for one
   requested core. The Python control's higher 1.29× is consistent with
   host-side per-call work (NCHW→NHWC re-layout, input/output transfer,
   ~3–4 ms of the ~26 ms call) overlapping with the other process's device
   execution.
3. **Separate requested cores do not serialize that way (ResNet50).** With
   no Python, two processes on cores 0 and 1 reach 1.79× of one process.
   Per-call `rknn_run` time rises only from 23.0 to 25.7 ms. This is the
   strongest host-visible evidence so far *consistent with* the two NPU
   cores executing concurrently. It is still not proof: no device
   timestamps exist, accepted masks are not queryable, and the vendor
   binary does not check `rknn_set_core_mask`'s return value. The remaining
   ~10% gap to 2× points to a shared resource we did not measure (DDR
   bandwidth is a candidate: ~50 MB of fp16 weights per inference).
4. **Tiny CNN: per-call host cost dominates, so core assignment is
   invisible.** `rknn_run` is ~0.08 ms of a ~1 ms Python call. In both
   engines the same-core control scales as well as separate cores.
   Whatever limits a single process is per-process (CPU-side submission,
   Python wrapper work), not NPU-core occupancy. This refines, rather than
   contradicts, the #13 null result. The "model too small" hypothesis is
   now supported from a second direction.
5. **Single-process vendor tiny-CNN throughput is unstable** (8.2k–13.9k
   rps across repeats; per-call p50 0.06–0.12 ms). Both two-process arms are
   steadier, so the ×2 ratios against this baseline are noisy. Compare the
   two-process arms with each other, not against the baseline. In the
   separate-cores arm the core-1 process was the slower of the pair in all
   6 repeats (fairness 0.75–0.99). The control showed no such asymmetry
   with the same spawn order. Cause unknown; not interpreted further.
6. **Host-state bimodality recurs in Python processes only.** One ResNet50
   baseline repeat (29.2 rps, p50 34 ms) and one process in one
   separate-cores repeat (27.5 rps; fairness 0.80) ran in the slow mode
   documented in #17. It never appeared in 18 vendor ResNet50 executions,
   whose loop has no per-call host work. That fits a host-CPU-speed
   explanation (CPU frequency or A72/A53 placement), but neither was
   measured. Medians are unaffected.
7. Vendor and python throughputs measure different per-call work (see the
   engine table), so compare them only through within-engine ratios.
   Vendor numbers never enter `benchmark.py` tables.

## Engineering consequence

A multi-process execution mode is needed to exploit both requested NPU
cores from Python. Threads in one interpreter capture only a fraction of the
separate-cores headroom this experiment shows. This is a requirement for
future engine work, not something implemented here. (#25 implemented it as
`multicontext_experiment.py --processes`. The section below measures how much
it gains once placement is pinned.)

## NOT measured

Device-side core execution, timestamps, or utilization; the accepted core
mask (not exposed, G0) and the vendor binary's `rknn_set_core_mask` return
value; GIL hold/release directly; CPU frequency, governor, and process-to-
CPU placement (no affinity set); NPU/DDR devfreq; memory bandwidth; power and
thermals; vendor-engine output correctness (zero input, no reference); the
cost of the vendor binary's per-iteration `printf` and of the orchestrator's
pipe readers (identical across arms); skew between vendor process loop
starts (handled by the all-active window, not eliminated); quantized
models; batch > 1.

## Provenance

Each `run.json` records `git_commit` 2164a6b with `git_dirty=true`. The
board copy is not a git checkout of this branch (stale HEAD; files synced by
copy). Before the runs, `benchmark.py` and `multicontext_experiment.py` on
the board were checked byte-identical (MD5) to `origin/main` 1dfe7f2.
`process_parallel_experiment.py` ran on the board at MD5 `c9350483…`. The
committed version differs only in one pre-run check: it now aborts when the
binary's build-provenance file is missing, where the measured version
recorded `null`. No measured run took that path; all four vendor `run.json`
files carry build provenance matching binary SHA256 `abdf4ced…`. run.json also carries
the loaded librknnrt path + SHA256, model/input/reference hashes, binary
SHA256 + build provenance (vendor engine), host identity, resolved
packages, load averages, arm order per repeat, seed, per-process PIDs/return
codes, clock info, and the coverage map. Raw evidence stays local and
uncommitted: `results_process_{vendor,python}_{small,resnet50}{,_repeat}/`
(run.json, events.jsonl, analysis.json, per-process stdout logs) and the
matching `*_run.log` files. Running `--reanalyze` on all 8 result
directories on the host (stdlib Python only) reproduced each board-written
`analysis.json` byte-identically.

## 2026-10-26: `multicontext_experiment.py --processes` validation (issue #25)

Pre-registered in `docs/preregistration-multicontext-processes.md` (commit
160ab4f, pushed before any measured run).

**The run.** It ran unattended from 21:21:36Z to 21:31:47Z: 4 invocations.
- **Modes:** two passes, each with one thread-mode and one processes-mode
  invocation.
- **Workload:** the ResNet50 5-arm matrix, 30 warm-up + 200 requests per
  context, 3 repeats.
- **Pinning:** everything pinned to the A72 cluster (CPUs 4–7). The parent and
  all 42 worker processes were verified.

Every invocation recorded `git_commit` 160ab4f with a clean tree. All 16,800
requests were correct (max_abs_error as in #24), and every context mapped
`/usr/lib/librknnrt.so` (2.3.2). All quantities are host-observed; call times
are wall time, not NPU time.

**The new mode reproduces #18 exactly. The surprise is thread mode: pinned to
the A72 cluster, it is almost as good.**

| Invocation | arm 1 (core 0) | arm 3 (cores 0+1) | arm 5 (control 0+0) | separate / control |
|---|---|---|---|---|
| p1 threads | 37.22 | 65.14 (63.48–66.83) | 47.61 (47.57–47.67) | **×1.368** |
| p1 processes | 37.39 | 67.39 (66.97–68.00) | 48.17 (48.06–48.25) | **×1.399** |
| p2 processes | 37.20 | 68.09 (67.85–68.36) | 48.07 (47.99–48.16) | **×1.416** |
| p2 threads | 37.44 | 66.47 (62.99–67.04) | 47.51 (47.49–47.62) | **×1.399** |
| #18 python processes (unpinned) | 37.4 / 37.3 | 68.0 / 68.2 | 48.0 / 48.1 | ×1.417 / ×1.416 |
| #17 threads (unpinned) | 36.95 / 29.83 | 55.10 / 55.05 | 47.65 / 48.35 | ×1.156 / ×1.139 |

Throughput is median requests/s over 3 repeats, with the per-repeat range in
parentheses. #17's and #18's rows are recomputed from their recorded
`analysis.json`; #18's are its union-window figures, as here.

### Predictions

| | Rule (pre-registered) | Pass 1 | Pass 2 | Result |
|---|---|---|---|---|
| P1 | processes separate/control in [1.32, 1.52] (#18 ± 0.10) | 1.399 | 1.416 | **PASS** |
| P2 | processes − threads ≥ 0.15 | +0.031 | +0.017 | **FAIL** |
| P3 | threads in [1.05, 1.25] (reproduces #17) | 1.368 | 1.399 | **FAIL** |
| P4 | slowest processes arm-3 repeat > fastest arm-5 repeat | 66.97 > 48.25 | 67.85 > 48.16 | **PASS** |
| V | integrity (correctness, 4200 rows = 7 contexts × 200 × 3 repeats, clean tree, CPUs 4–7 for every process, CLOCK_MONOTONIC, runtime, protocol) | valid | valid | **PASS** |

The registered validation rule ("P1, P2 and V pass") is **not met**: P2
failed. The processes mode does what it was built to do. It reproduces #18's
process-level result to within 0.02, and its repeats separate cleanly. What
failed is the premise behind P2 and P3: under pinning, thread mode does not
sit near #17's ceiling.

### Interpretation

1. **For ResNet50, #17's thread-mode ceiling was mostly placement, not the
   interpreter.**
   - **#17's repeats:** its thread-mode arm-3 repeats were bimodal: 55.1 /
     63.7 / 55.0 and 63.0 / 55.0 / 54.5 rps.
   - **Fast repeats:** the ~63 rps repeats match today's pinned thread mode
     (62.99–67.04).
   - **Slow repeats:** #17's arm-3 median p50 was 36.2 ms in invocation 1
     (two of its three repeats at ~55 rps), against 28.8–29.9 ms pinned here.
     That fits at least one context doing its host work on an A53, which #24
     showed costs ~7.5 ms per call.
   - **What pinning does:** it removes that mode, and thread mode reaches
     ×1.37–1.40.
   - **Not measured:** placement was not recorded in #17. This is the
     consistent reading, not an attribution; follow-up #44 tests it.
2. **A small interpreter effect remains.** Pinned, processes beat threads in
   arm 3 by 2.4–3.5% in each pass (67.4 vs 65.1, 68.1 vs 66.5 rps).
   - **Spread:** thread mode's arm-3 repeats spread wider (63.0–67.0 vs
     67.0–68.4).
   - **Control:** in the same-core control, processes are ~1% faster (48.1–48.2
     vs 47.5–47.6). The same-core ceiling is set below Python, as #18 found.
3. **The other arms are unchanged by the mode:** single context ~37.2–37.4
   rps, dual mask ~41 rps, cores symmetric (×1.00–1.01).
4. **#18 interpretation 1 is qualified, not reversed.** For ResNet50, process
   isolation is worth ~3% once placement is pinned, not the 55 → 68 rps #18
   inferred from an unpinned thread baseline. The tiny-CNN gap (~1050 vs
   ~1620 rps) is host-work-bound, where the interpreter matters most, and was
   not re-measured.
5. **Engine guidance:**
   - Thread mode stays the default, for comparability with the recorded
     baselines.
   - Either mode should be pinned (`--cpus`) for any comparison that cares
     about host-side call time.
   - `--processes` remains the mode with one interpreter per context and the
     cleanest repeat-to-repeat separation.

### Smoke and disclosures

- **Pre-registration erratum:** the pre-registration's V rule text said "1400
  rows", omitting the 3 repeats. The registered analysis code required 4200,
  and the run was evaluated against it unchanged. The erratum is marked in the
  pre-registration.

- **Smoke (not data, commit ce85216):** 20 requests × 1 repeat. It gave
  ×1.387 (processes) and ×1.011 (threads). The 20-request window understated
  thread mode badly. Nothing was changed after the smoke; P1–P4 and V were
  drafted before it.
- **Keeper and audio:** one keeper ssh session spanned the run. The user audio
  units were stopped before the start and restored after it.
- **Status check:** one status ssh came at 21:35:30Z, after the run ended at
  21:31:47Z.
- **No invocation failed; nothing was re-run.**

### Coverage — NOT measured

- Device-side core execution or timestamps; the accepted core mask (G0):
  **NOT measured**.
- NPU execution time on the device: **NOT measured**.
- Per-request CPU placement in the engine: not recorded. Placement was set
  (`--cpus 4-7`) and verified per process, not traced per request.
- GIL hold/release: not measured. Unpinned behaviour of either mode: not
  re-measured (#44).
- Energy, power and thermal state: NOT measured.

### Provenance

- **Code:** branch `feature/multicontext-processes` at 160ab4f on the board
  (git bundle), tracked tree clean for all 4 invocations.
- **Board:** the same boot as #24 and #20 (2026-10-26 19:41:43). Governors
  uncontrolled.
- **Model and runtime:** ResNet50 `0f754bf5…df120` (input `e912d821…a394c`,
  reference `d1ea19f0…c405e`, atol 0.06, rtol 0). librknnrt 2.3.2
  `d31fc19c…738e8`.
- **Evidence:** gitignored, pulled to the host.
  - `results_board_multicontext_modes_runs/p<pass>_<mode>/`: `run.json`
    (schema multicontext-0.2, with execution mode, per-execution worker
    records and CPU affinity), `requests.jsonl` and `analysis.json`. Processes
    mode also has `logs/` with each worker's shard, `worker.json` and stdout.
  - `results_board_multicontext_modes/`: progress log, audio-daemon
    snapshots, the smoke, and `report.json`.
- **Analysis:** `scripts/multicontext_modes_analyze.py` (stdlib).
  `multicontext_experiment.py --reanalyze` is mode-agnostic.
