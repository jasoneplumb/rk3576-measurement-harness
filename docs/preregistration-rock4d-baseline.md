# Pre-registration: consolidated ROCK 4D baseline (issue #107)

Committed and pushed before any measured window. The rules here are fixed. A
result outside a prediction is a finding, never a cue to adjust the protocol.
A failed window is recorded as failed; the one registered re-run exception is
in "Re-run policy" below.

**Run the session from the commit that merges this file.** The executable
configuration is `configs/baseline-rock4d.json`; its SHA256 is recorded by
every arm and checked by the analyzer. No session parameter lives anywhere
else.

## Question and scope

Every quantity below has been measured on this board before, but never
together. #38 measured MobileNetV2 accuracy and latency with power NOT
measured. #56 and #60 measured whole-device power for the KWS pipeline only.
This session reports all of them for one workload on one boot:

- inference latency: synchronous call wall time, never accelerator execution time
- throughput: closed loop, one stream, one process
- power: boundary 3, whole-device at the board DC input as wired
- energy per inference: whole-device, and above idle
- accuracy: top-1 on the fixed 1000-image ImageNetV2 matched-frequency subset
- software versions

It is a baseline with stated coverage and uncertainty. It is not an
optimization and not a device rating: no TOPS, FPS-per-watt or MLPerf figure
is derived.

## Device under test and instrument

- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12, kernel
  `6.1.84-13-rk2410-nocsf`. Governors are the boot defaults and are recorded,
  never set. No cooling or ambient control.
- **Workload:** MobileNetV2 fp16 (`artifacts/mobilenetv2_rk3576.rknn`,
  SHA256 `36af7838…d72b2`) and int8 (`artifacts/mobilenetv2_i8_rk3576.rknn`,
  `a943fa37…f71ac`), the models #38 registered. Corpus
  `artifacts/imagenetv2/eval_inputs.npy` (`76d6de64…5dbaa`). Runtime
  librknnrt 2.3.2 at `/usr/lib/librknnrt.so` (`d31fc19c…738e8`). Full digests
  are in the configuration; preflight refuses a board whose files differ.
- **Instrument:** FNIRSI FNB58 (serial `0ACE09F574F1`) inline at the board DC
  input, logged at 100 samples/s nominal by `scripts/fnb58_logger.py` on the
  bench host. Operator-stated chain on 2026-11-14: supply → FNB58 → board.
  The meter is never probed with a write; presence is checked by enumeration
  only.

## Protocol

One boot. One continuous FNB58 capture, started before the first window and
stopped after the last. Six windows in this order, two counterbalanced passes:

    1:idle  1:fp16  1:i8  2:i8  2:fp16  2:idle

Each window is one detached board process (`scripts/baseline_load.py run`)
that runs for 340 s: 30 s settle, 300 s window, 10 s tail. The host driver
(`scripts/baseline_session.sh`) probes the host-board clock offset, launches
the arm, makes **no ssh connection to the board while the arm runs**, waits
for it to exit, and probes the offset again. Windows are 30 s apart.

- **Idle arm:** a sleeping process. No ssh session is open. User audio units
  are not controlled.
- **Load arm:** the process pins itself to CPUs 4-7, loads the whole corpus
  into memory, opens one RKNNLite context at core mask 0, makes 30 warm-up
  calls, then runs the 1000 images cyclically and back to back through
  `benchmark.timed_iteration` (copy → synchronous call → argmax). After every
  call, outside the timed region, it takes one `CLOCK_MONOTONIC` stamp.

After the six windows, outside every power window:

- **Golden latency protocol:** `scripts/benchmark.py` at the project defaults
  (30 warm-up + 200 measured × 3 runs), one invocation plus an independent
  repeat, for each of fp16 and int8, on the stored golden input at atol 0.1 /
  rtol 0, pinned to CPUs 4-7.
- **Vendor control:** the unmodified `rknn_benchmark`, 200 loops, on each
  model, with `LD_LIBRARY_PATH=/usr/lib`.
- **Versions:** `scripts/baseline_load.py versions`.

Host and board both run from a clean tree at the run commit. The host driver
runs from a detached worktree at that commit.

## Registered rules (implemented in `scripts/baseline_analyze.py`)

- **Load window.** It opens at the first post-call stamp at least 30 s after
  the loop start and closes at the last stamp at most 300 s later. The
  inferences between the two stamps are counted, not estimated.
- **Idle window.** `[start + 30 s, start + 330 s]` of the sleeping process.
- **Clock mapping.** Board monotonic → board wall time through the anchor pair
  taken at the loop start → host time through the median measured offset.
- **Power and its uncertainty.** #56's rules, reused from
  `scripts/fnb58_energy_analyze.py` with its constants: packet power is the
  mean v×a of the packet's CRC-valid samples; energy is the trapezoidal
  integral over packets spaced ≤ 0.5 s; mean power is energy over covered
  time; relative uncertainty is `2·u_offset/T + gap fraction + CRC-bad
  fraction`.
- **Throughput** = counted inferences ÷ window length.
- **Latency** = percentiles (median, p90, p95, p99, linear interpolation) of
  `inference_us` over the in-window calls, per window and pooled per arm.
- **Energy per inference, whole-device** = mean power × window length ÷
  counted inferences, per window; the arm figure is the mean of its two
  passes. Its uncertainty is the window's power uncertainty.
- **Energy per inference, above idle** = (load − same-pass idle) × window
  length ÷ counted inferences. The power difference is resolved only beyond
  `max(u_a + u_b, u_repeat)`, where `u_repeat` is the largest same-arm
  pass-to-pass mean-power difference over the three arms (#60's floor rule).
  That floor, scaled by window length ÷ inferences, is the figure's
  uncertainty.
- **Accuracy.** Per image, the top-1 of its first call across the arm's valid
  windows; Wilson 95 % interval; agreement with the host fp32 reference top-1
  (`host_logits.npy`); fp16 against int8 by exact two-sided McNemar. Images
  whose top-1 changed between calls are counted.
- **Validity of a window.** All of: the arm's record is complete; a window was
  selected and is between 298 s and 300 s long; wall and monotonic clocks
  disagree by ≤ 5 ms across the arm; the board tree was clean; the arm's
  configuration SHA256 equals the analyzer's; no process of another project
  ran before or after the arm; model, corpus and runtime digests equal the
  configuration; the capture has its stop record; coverage ≥ 99 %; CRC-bad
  ≤ 0.1 %; each offset uncertainty ≤ 0.5 s, their spread ≤ 0.5 s, and two
  probes present; ≥ 99 % of samples ≥ 4.75 V; a load window counted at least
  one inference.
- **Validity of the session.** Every window valid, one boot id, one git
  commit, and the golden, vendor and version evidence present. The analyzer
  writes this as `baseline_complete`.
- A prediction about an arm is decided only when every scheduled window of
  that arm is valid. Missing evidence is a FAIL.

## Predictions

Drafted after the smoke disclosed below. They are sanity bounds on a baseline,
not hypotheses about a mechanism.

- **P1, idle in band:** 2.0 W ≤ idle mean power ≤ 4.0 W.
- **P2, load resolved:** each load window exceeds its same-pass idle window by
  more than `max(u_a + u_b, u_repeat)`.
- **P3, fp16 matches host:** board fp16 top-1 equals host fp32 top-1 on
  ≥ 99.0 % of images.
- **P4, fp16 accuracy tracks host:** |board fp16 accuracy − host fp32
  accuracy| ≤ 0.02.
- **P5, int8 faster:** int8 throughput exceeds fp16 throughput in both passes.
- **P6, int8 cheaper:** int8 whole-device energy per inference is below
  fp16's.
- **P7, sampling health:** every window has coverage ≥ 99 %, CRC-bad ≤ 0.1 %,
  and ≥ 99 % of samples ≥ 4.75 V.

## Interpretation (fixed now)

- **The baseline is established** iff `baseline_complete` is true. The
  figures are then reported whatever the predictions say.
- A failed prediction is reported as a finding next to the figure it concerns.
- If P2 fails for an arm, that arm's above-idle energy per inference is
  reported as **not resolved**; the whole-device figure stands.
- The golden int8 invocations are expected to fail output validation: #38
  showed atol 0.1 is derived from the fp16 simulator and does not bound int8.
  That is a recorded result, not a session failure; their latency samples are
  complete either way.

## Re-run policy (registered now, before any window)

If any window is invalid for an infrastructure or instrument reason (meter
wedge, logger crash, coverage or offset failure, a boot inside the session, a
missing file, another project's process), **the whole session may be re-run
once**, complete, on a fresh boot or the same one, into fresh evidence
directories. Both attempts are disclosed. A session is never re-run because
of a value it measured, and no single window is re-run in isolation: a board
window directory is never overwritten.

## Disclosures: what was seen before this file

- **All of #38** (`docs/results-mobilenetv2.md`): host fp32 531/1000, board
  fp16 531/1000 with 99.6 % agreement, int8 525/1000 with 85.4 % agreement,
  McNemar p = 0.48; Python call medians 10.26 ms (fp16) and 8.21 ms (int8);
  vendor averages 4.62 ms and 2.77 ms. P3 and P4 therefore predict a
  replication.
- **All of #56 and #60:** idle 2.97–3.00 W with that session's peripheral
  set; `u_repeat` 27.3 mW at 600 s windows.
- **This experiment's smoke, NOT DATA** (2026-11-14 04:28–04:32Z, commit
  `9290b81`, 20 s windows, one pass, a smoke configuration kept outside both
  checkouts): idle 2.27 W; fp16 3.69 W, 91.9 inferences/s, median call
  10.78 ms, 40.1 mJ per inference whole-device; int8 3.62 W, 107.5
  inferences/s, median call 8.71 ms, 33.7 mJ; top-1 531 and 525; vendor
  averages 4.08 ms and 3.09 ms; all three windows valid; relative power
  uncertainty 1.5–1.7 % at 20 s. With one pass there is no `u_repeat`, so P2
  was undecided. The smoke forced two tooling changes, both merged before
  this file (#108): completeness requires the golden and vendor evidence, and
  the golden log line reports its exit code. Review of #108 then gated every
  prediction on the validity of its arm's windows, made "resolved"
  directional (load above idle), and added the analysis environment to the
  summary.
- **Smoke idle is 0.7 W below #56's idle.** The peripheral set and the idle
  condition differ (no keeper session, different attached devices). P1's band
  is wide for that reason; the peripheral set is recorded after the session.
- **Board stability.** The board powered itself off four times on 2026-11-10
  through its PMIC power-key input, and once more without ssh on 2026-11-11.
  The smoke's boot (2026-11-14 04:13:58Z) ended without an orderly shutdown
  some time after its last journal entry at 04:32:40Z, ten seconds after the
  smoke's last ssh; the cause is unread. The board came back by itself and
  the current boot began 06:06:35Z (`uptime -s`), with zero power-key events
  and an idle load average at 16:48Z, 10 h 41 min later. A boot inside the
  session makes it invalid (one boot id), and the re-run policy covers it.
- **Shared board.** Another project uses this board. Preflight refuses while
  its processes run, and each arm records them before and after itself.

## Deviations from #38's conditions, by design

- The submitting process is pinned to CPUs 4-7 (#38 ran unpinned). #44 showed
  placement predicts the latency mode; pinning makes this baseline repeatable.
- The corpus is held in memory, not memory-mapped, so no storage read falls
  inside a power window.
- One invocation runs the corpus about 30–40 times in a row, where #38 ran it
  once per pass.

## Coverage — NOT measured

- NPU execution time. Every latency is synchronous call wall time.
- Boundary 1 (inference-only energy) and boundary 2 (per-rail energy). The
  board has no rail current sensing. The above-idle figure is a whole-device
  difference, not NPU energy.
- The accepted NPU core mask. The requested mask is recorded.
- Instrument absolute calibration and meter self-consumption.
- Thermal steady state and ambient temperature. Zone temperatures are
  recorded before and after each arm; 300 s windows do not establish a
  plateau.
- ImageNet validation accuracy; accuracy beyond top-1.
- Batching, multi-stream or offline throughput; any model other than
  MobileNetV2.
- int8 fidelity against a properly derived int8 tolerance.
