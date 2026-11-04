# No instrumented power-path state tracks A0's wander — 2026-11-04 (issue #67)

Pre-registered in `docs/preregistration-power-path.md` (#82, `6546135`),
registered on owner adjudication and merged before any measured window. The
tooling it registered was committed before the first window too: the analyzer
in #83 (`76d4ee6`) and the extended mark, both-policy pin and driver hook in #84
(`b4f9a37`).

The session ran 24 windows of 240 s: arms A0 and C1000, with **both** CPU
policies pinned at `performance` for the whole session, in six blocks
alternating A0 C1000 C1000 A0 and C1000 A0 A0 C1000. It ran on one boot of the
board (2026-11-03 01:28:08 UTC), from 03:05:49.923Z to 05:42:18.926Z on
2026-11-04, inside one continuous 9,576 s FNB58 capture logged at 100
samples/s on the bench host. **All 24 windows are valid under the twelve
registered checks.**

**Predictions:** P1, P2, P2b, P3 and P4 PASS. **P5, P6 and P7 FAIL**, each
recorded as a finding. **`path_verdict`: `none_nominated`.**

Power figures are **boundary 3, whole-device at the board DC input as wired;
host-integrated from FNB58 samples**. The operator re-recorded the chain as
**supply → FNB58 → board**, STEMMA speaker **not connected**, and the USB set
was verified against #60/#67/#78's at pre-flight. Boundaries 1 and 2 are NOT
measured. **No difference reported here is attributed to any subsystem.**

## Headline

**With both CPU clusters held at maximum frequency for 100 % of every window,
A0 wandered across 216 mW — and not one of the 43 instrumented power-path
states changed across A0's windows.**

- **The pin held exactly:** pin share **1.000 on both policies in every
  window**.
- **A0 wandered:** within-block pairs up to **98.4 mW** (bracketing 98.3,
  adjacent 98.4), a 12-window range of **216.0 mW** (P4 PASS).
- **Every power-path covariate was constant across A0's windows:** every
  regulator's set point and state at both marks (**0 regulator events in any
  A0 window**), and every USB device's and controller's in-window active
  share. So no covariate could be compared (`comparisons_made: 0`), and
  `none_nominated` is not a threshold miss. Regulator states are **instants at
  the marks**, not integrated over the window; the USB shares are integrated
  (see "Power path and the two arms").
- **C1000 repeated far better than A0, but missed its bound** (P5 FAIL, both
  clauses): worst pair 27.2 mW against 14.8, range 42.1 mW against 40.9.

| Registered quantity | Threshold | Measured | |
|---|---|---|---|
| Pin share, both policies, every window (P3) | ≥ 0.999 | **1.000** | PASS |
| `u_A0` (P4) | > 27.3 mW | **98.4 mW** | PASS |
| `u_C1000` (P5) | ≤ 14.8 mW | 27.2 mW | FAIL |
| `R_C1000` (P5) | ≤ 40.9 mW | 42.1 mW | FAIL |
| Nominated power-path covariates (P6) | ≥ 1 | **0 of 43; all constant** | FAIL |
| DDR one operating point, every window (P7) | ≥ 0.999 | min 0.9939 — **C1000 only** | FAIL |
| Mean `d_b` = A0 − C1000 | reported | +3.8 mW, not resolved | — |
| Registered floor | — | 98.4 mW | — |

### Does `none_nominated` meet #67's irreducibility bar?

The registration requires this document to argue it, not assume it. #67's
second acceptance path is "the residual shown irreducible at this boundary
with this instrument".

**What the three controlled or instrumented sessions now establish together,
for A0 at the block timescale:**

- the wander persists with the A72 pinned (#78), and with **both** clusters
  pinned (here);
- in A0's windows the NPU sits at one clock, the DDR at one operating point,
  and Wi-Fi is quiet (#67, #78, here);
- **every regulator state and set point the board exposes is identical at both
  marks of every A0 window, and every USB device's in-window runtime power
  share is constant**, while A0 spans 216 mW (here) — with the limit that a
  regulator switching *between* the marks would not be seen;
- thermal state does not track within-pair swings at the sensors' resolution
  (post-hoc, #67 comment, 2026-11-03);
- the computation is bit-identical across every window of every session.

**What has not been shown:**

- **Per-rail current** is not measurable on this board, so the wander cannot be
  located below boundary 3.
- **PMIC-internal modes** not exposed through sysfs, and **the supply and the
  meter themselves**, are uninstrumented. Against a meter-only or supply-only
  explanation stands the arm contrast: C1000 in the same session, on the same
  supply and meter, spans 42.1 mW against A0's 216.0 mW. That contrast is now
  weaker than in #67 (P5 failed narrowly), but it is still a factor of five.

**Assessment.** At boundary 3, with this instrument and every control and
observable the board exposes to software, A0's block-timescale wander has
**not been reduced by any manipulation tried and is not tracked by any state
observed**. That meets #67's second path in the sense the issue can test: the
residual is irreducible **at this boundary with this instrument**, with the
standing floor for cross-window comparisons unchanged at **27.3 mW**. It does
**not** show the residual is irreducible in principle; locating it would need a
new instrument (per-rail current sensing), which is outside #67's scope.
**Closing #67 on that basis is the owner's decision.**

## Predictions

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| P1 | Every window valid under the twelve checks; ≥ 3 valid blocks | 24/24 valid; 6/6 blocks valid | **PASS** |
| P2 | ≥ 99 % of every window's samples ≥ 4.75 V | 100 % in all 24 | **PASS** |
| P2b | Every mark's snapshot ≤ 1.0 s | 0.065–0.077 s (48 marks) | **PASS** |
| P3 | Pin share ≥ 0.999 on both policies, every valid window | 1.000 everywhere | **PASS** |
| P4 | `u_A0` > 27.3 mW | 98.4 mW | **PASS** |
| P5 | `u_C1000` ≤ 14.8 mW and `R_C1000` ≤ 40.9 mW | 27.2 mW and 42.1 mW | **FAIL**, both clauses |
| P6 | ≥ 1 covariate non-constant over A0 with \|ρ\| ≥ 0.80 | 43 covariates, all constant over A0 | **FAIL** |
| P7 | DDR ≥ 99.9 % at one point and ≤ 1 MB traffic, every window | DDR 0.9939–0.9987 in 10 C1000 windows; traffic ≤ 7,840 B | **FAIL** (DDR clause, C1000 only) |

**P5's registered reading:** under fixed clocks the wander is not *specific*
to the continuous arm. Here that reading is weak: C1000's pairs are
1.1–27.2 mW and its range 42.1 mW, against A0's 5.7–98.4 mW and 216.0 mW. The
worst C1000 pair (27.2 mW, block 1, adjacent) is the only one above 19.7 mW.

**P7** fails exactly as #67's P6 DDR clause did: the DDR leaves its top
operating point for up to 0.6 % of a window, **only in C1000 windows** — the
arm that wanders less. A0's twelve windows all read 1.0000.

## Blocks

| Block | Orientation | w1 | w2 | w3 | w4 | A0 pair (mW) | C1000 pair (mW) | `d_b` (mW) |
|---|---|---|---|---|---|---|---|---|
| 1 | A0 C1000 C1000 A0 | 3.2103 | 3.3050 | 3.2778 | 3.2746 | 64.4 (br) | 27.2 (adj) | −49.0 |
| 2 | C1000 A0 A0 C1000 | 3.2795 | 3.3342 | 3.2465 | 3.2992 | 87.7 (adj) | 19.7 (br) | +1.0 |
| 3 | A0 C1000 C1000 A0 | 3.4188 | 3.3056 | 3.3079 | 3.3453 | 73.4 (br) | 2.3 (adj) | +75.3 |
| 4 | C1000 A0 A0 C1000 | 3.3104 | 3.2760 | 3.2818 | 3.3166 | 5.7 (adj) | 6.2 (br) | −34.6 |
| 5 | A0 C1000 C1000 A0 | 3.3011 | 3.2764 | 3.2775 | 3.2028 | 98.3 (br) | 1.1 (adj) | −25.0 |
| 6 | C1000 A0 A0 C1000 | 3.2745 | 3.2823 | 3.3807 | 3.2786 | 98.4 (adj) | 4.1 (br) | +55.0 |

| | Bracketing max (n) | Adjacent max (n) | Range |
|---|---|---|---|
| A0 | 98.3 mW (3) | 98.4 mW (3) | 216.0 mW |
| C1000 | 19.7 mW (3) | 27.2 mW (3) | 42.1 mW |

As in #78's pinned arm, **A0's wander is as large between adjacent windows
(~398 s apart) as between bracketing ones** — under fixed clocks it does not
need the wider separation.

**Resolution:** summed budget 11.9 mW; scatter `2·SD(d_b)/√6` = 41.4 mW (SD
50.7 mW); `u_block` 98.4 mW. **Floor 98.4 mW.** Mean `d_b` = +3.8 mW, not
resolved; block differences range −49.0 to +75.3 mW.

## Windows as executed

The board's `CLOCK_MONOTONIC` rises across all 48 marks, 92,261.5 →
101,650.5 s: **one boot**.

| Block | Pos | Arm | Start mark (UTC) | Length | u_offset | Mean power | Budget | DDR top share |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | A0 | 03:05:49.923Z | 240.530 s | 0.1387 s | 3.2103 W | ± 4.51 mW | 1.0000 |
| 1 | 2 | C1000 | 03:12:27.903Z | 240.479 s | 0.1397 s | 3.3050 W | ± 4.53 mW | 0.9991 |
| 1 | 3 | C1000 | 03:19:05.312Z | 240.471 s | 0.1249 s | 3.2778 W | ± 3.98 mW | 0.9995 |
| 1 | 4 | A0 | 03:25:42.127Z | 240.458 s | 0.1306 s | 3.2746 W | ± 3.96 mW | 1.0000 |
| 2 | 1 | C1000 | 03:32:19.263Z | 240.464 s | 0.1249 s | 3.2795 W | ± 4.37 mW | 0.9965 |
| 2 | 2 | A0 | 03:38:57.131Z | 240.492 s | 0.1658 s | 3.3342 W | ± 4.86 mW | 1.0000 |
| 2 | 3 | A0 | 03:45:35.444Z | 240.507 s | 0.1367 s | 3.2465 W | ± 4.15 mW | 1.0000 |
| 2 | 4 | C1000 | 03:52:13.568Z | 240.572 s | 0.1362 s | 3.2992 W | ± 4.51 mW | 0.9977 |
| 3 | 1 | A0 | 03:58:50.558Z | 240.517 s | 0.1364 s | 3.4188 W | ± 4.46 mW | 1.0000 |
| 3 | 2 | C1000 | 04:05:28.071Z | 240.510 s | 0.1359 s | 3.3056 W | ± 4.21 mW | 0.9978 |
| 3 | 3 | C1000 | 04:12:05.432Z | 240.502 s | 0.1368 s | 3.3079 W | ± 4.23 mW | 0.9955 |
| 3 | 4 | A0 | 04:18:43.055Z | 240.529 s | 0.1371 s | 3.3453 W | ± 4.45 mW | 1.0000 |
| 4 | 1 | C1000 | 04:25:20.709Z | 240.480 s | 0.1366 s | 3.3104 W | ± 4.38 mW | 0.9947 |
| 4 | 2 | A0 | 04:31:58.291Z | 240.543 s | 0.1449 s | 3.2760 W | ± 4.33 mW | 1.0000 |
| 4 | 3 | A0 | 04:38:36.026Z | 240.503 s | 0.1455 s | 3.2818 W | ± 4.39 mW | 1.0000 |
| 4 | 4 | C1000 | 04:45:13.581Z | 240.505 s | 0.1356 s | 3.3166 W | ± 4.19 mW | 0.9946 |
| 5 | 1 | A0 | 04:51:51.185Z | 240.529 s | 0.1410 s | 3.3011 W | ± 4.10 mW | 1.0000 |
| 5 | 2 | C1000 | 04:58:28.611Z | 241.510 s | 0.1904 s | 3.2764 W | ± 5.67 mW | 0.9980 |
| 5 | 3 | C1000 | 05:05:07.209Z | 240.944 s | 0.2256 s | 3.2775 W | ± 7.00 mW | 0.9987 |
| 5 | 4 | A0 | 05:11:46.721Z | 240.583 s | 0.1360 s | 3.2028 W | ± 4.02 mW | 1.0000 |
| 6 | 1 | C1000 | 05:18:24.103Z | 240.565 s | 0.1416 s | 3.2745 W | ± 4.54 mW | 0.9939 |
| 6 | 2 | A0 | 05:25:02.887Z | 240.572 s | 0.1427 s | 3.2823 W | ± 4.69 mW | 1.0000 |
| 6 | 3 | A0 | 05:31:40.533Z | 240.524 s | 0.1471 s | 3.3807 W | ± 4.84 mW | 1.0000 |
| 6 | 4 | C1000 | 05:38:18.441Z | 240.485 s | 0.1407 s | 3.2786 W | ± 4.84 mW | 0.9960 |

Every window is 240.458–241.510 s mark-to-mark, inside [230, 270] s. The
per-window budget ran 0.121–0.214 % (± 3.96–7.00 mW); the two widest are block
5's C1000 windows (disclosure 3).

## Power path and the two arms (descriptive)

**The instrumented power path, over A0's twelve windows:** 32 regulators, 31
with a readable set point (from `vdd_gpu_s0` 712,500 µV to `vcc5v0_host`
5,000,000 µV; e.g. `vdd_cpu_big_s0` 887,500 µV and `vdd_cpu_lit_s0`
862,500 µV at the pinned maximum, `vdd_npu_s0` 812,500 µV), **identical at
both marks of every A0 window (0 regulator events)**; 11 USB devices and
controllers, each with an in-window active share of exactly 1.0 (the hubs,
reSpeaker, keyboard, touchpad, mouse, Wi-Fi and `usb3`) or 0.0 (the suspended
controllers `usb1`, `usb2`, `usb4`), unchanged in every window of either arm.
Wi-Fi runtime power control `on`, status `active`, throughout.

**In C1000 the regulators do move at the marks**, in 4 of 12 windows, and only
in ways its duty cycle predicts: `vdd_npu_s0` is caught **disabled** at one mark
and **enabled** at the other in three windows (b1 w3, b3 w3, b4 w1 — C1000
computes in 1 s bursts, so its NPU rail powers down between them), and
`vdd_ddr_s0` steps 725,000 → 800,000 µV in one (b2 w4, a DDR frequency change,
matching P7). A0, computing on every 20 ms frame, never shows either.

**The limit this exposes.** Regulator states are **instants at the two marks**,
not integrated over the window: C1000's NPU rail evidently toggles many times
inside a window, and the marks catch it in one state or the other by chance.
A regulator in A0 switching *between* the marks and back would not be seen.
The USB shares, by contrast, come from cumulative counters and cover the whole
window exactly.

| | A0 (20 ms) | C1000 (1 s) |
|---|---|---|
| Range over 12 windows | 3.2028–3.4188 W (**216.0 mW**) | 3.2745–3.3166 W (**42.1 mW**) |
| Mean | 3.2962 W | 3.2924 W |
| NPU active share | 0.992–0.994 | 0.895–0.966 |
| ≥ 4.0 W excursion duty | 0.150–0.449 % | 0.648–3.159 % |
| Thermal (window means) | 51.9–55.0 °C, mean 54.0 | 52.7–54.7 °C, mean 53.7 |

## Findings

1. **No instrumented power-path state tracks A0's wander, because none
   changes.** Over A0's twelve windows, which span 216 mW, every regulator set
   point and state is identical at both marks, and every USB device's
   in-window runtime power share is constant. `none_nominated` is therefore
   the strongest form of this design's null: there was nothing to correlate.
   Its limit is that regulators are sampled at the marks, not integrated
   (C1000's NPU rail shows that rails can toggle unseen between marks).
2. **Fixing both CPU clocks does not remove the wander.** Together with #78
   (A72 pinned), the CPU frequency on either cluster is excluded as the source.
3. **The wander remains strongest in the continuous arm, but C1000 is not
   immune under fixed clocks.** C1000 missed both P5 bounds narrowly (27.2 /
   42.1 mW against 14.8 / 40.9); A0 is still five times wider.
4. **The DDR moves only in C1000 again** (P7), as in #67 — in the arm that
   wanders less, so it cannot account for A0's wander.
5. **#67's irreducibility path is argued above:** met at boundary 3 with this
   instrument and every software-exposed control and observable; not met in
   principle. The decision to close #67 is the owner's.
6. **Integrity is total.** All 24 runs completed; the offline recompute
   reproduced all **215,424** windows' logits bit for bit, with identical
   schedules, states and decisions.

## Deviations and disclosures

**No deviation from a registered rule.** Nothing was re-run.

1. **The pin and its restore behaved as registered.** Both policies read
   `performance` at all 48 marks; after `SESSION_END` the trapped restore
   returned both to `ondemand` **with the full boot tuning** (`up_threshold`
   25, `sampling_rate` 200000, `sampling_down_factor` 10, `io_is_busy` 1),
   verified on the board, and all 16 pin-log records read back what was
   requested. This closes #78's deviations 1–2.
2. **No operator ssh landed inside any window.** The sshd journal (read with
   `sudo` after `SESSION_END`) shows exactly one login inside each window, each
   within 2 s before its end mark (the end mark's own ssh), and no other.
3. **Block 5's C1000 windows ran long and less certain** — 241.510 s and
   240.944 s mark-to-mark, offset uncertainty 0.190 s and 0.226 s — inside every
   registered bound (≤ 270 s; ≤ 0.5 s), so valid, with wider budgets (± 5.67 and
   ± 7.00 mW). The cause (host or network latency at the marks) is not
   identified. Neither window sets a registered statistic: C1000's worst pair
   is block 1's.
4. **This session ran on a later boot** (2026-11-03 01:28:08) than #60, #67
   and #78 — the owner-approved reboot after #78. No cross-session comparison is
   registered.
5. **The registered tooling smoke** (one A0 window, 2026-11-04T01:51–01:58Z)
   passed all twelve checks, verified the tunables restore, and forced no
   tooling change. Not data.
6. **A Plantronics C320-M headset** connected after #78 was removed by the
   owner before this session; the USB set was verified at pre-flight.
7. **The ES8388 enumerated as card 2** this boot; scripts resolve it by name.
   Mixer guard: 0 reasserts.

## Coverage — NOT measured

- **Boundary 1 and boundary 2: NOT measured.** Regulators expose voltage, state
  and mode, **not current**; nothing here is per-rail energy.
- **Causation: NOT established**, and nothing is nominated.
- **CPU frequency as a variable: NOT varied** — held at maximum on both
  clusters.
- **PMIC-internal modes not exposed through sysfs, and supply-side behaviour
  upstream of the meter: NOT measured.**
- **USB power states: observed, not controlled** (all constant).
- **Regulator activity within a window: NOT measured.** Regulator states are
  read at the two marks only; switching between the marks is invisible.
- **Thermal: at the marks only**, ~0.923 °C per zone.
- **Per-inference energy, instrument calibration, meter self-consumption,
  ambient temperature: NOT measured or characterized.**
- **Arms other than A0 and C1000, and window lengths other than 240 s: NOT
  measured.** #66 is not answered.
- **The source of the ≥ 4.0 W excursions: still NOT identified.**

## Provenance

- **Code:** run commit `b4f9a37` on host (detached worktree) and board, both
  clean. Pre-registration `6546135` (#82); analyzer `76d4ee6` (#83); tooling
  `b4f9a37` (#84).
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12.13, kernel
  `6.1.84-13-rk2410-nocsf`; one boot (`uptime -s` 2026-11-03 01:28:08 UTC);
  load 0.01 and zones 47.2–51.8 °C before. Both CPU policies `performance`
  throughout, restored after; NPU, GPU, VOP and DMC at their defaults. Audio:
  ES8388 card 2; user audio units stopped and held by one keeper ssh, restored
  after; ADC check RMS 5.59 LSB, peak 15, non-zero 0.961. Peripherals as #67/#78;
  STEMMA not connected. Pipeline and capture pinned to CPUs 4–7.
- **Model and runtime:** `artifacts/kws_logits_rk3576.rknn` SHA256
  `d8f1bd2e…f2249`; librknnrt 2.3.2 SHA256 `d31fc19c…738e8`; capture
  `4efda832…4670`; detector parameters `2c277491…eedac` — unchanged since #67.
- **Instrument:** FNIRSI FNB58, VID:PID 2e3c:5558, serial `0ACE09F574F1`, inline
  at the board DC input (supply → FNB58 → board, operator-recorded). 957,672
  samples over 9,576.32 s = 100.005 samples/s; 239,418 packets, **0 CRC-bad**.
- **Bench host:** macOS, `caffeinate -dimsu` for the session; logger under a
  scratch venv with `hidapi==0.15.0`.
- **Analysis:** `scripts/power_path_analyze.py` in the pinned container
  `rkbase:latest`
  (`sha256:ecd5df33c90a6100f1220d223432ee0c8239dd2f8d2ad71b6230ca11835c4a00`):
  24 `window` invocations, then `report`.
- **Evidence** (gitignored, on the host), `results_board_kws_path/`: the
  capture, the 48 extended marks, `pin.jsonl`, per-window offsets and analyzer
  output, `report.json`, `session.log`, `schedule.txt`, `operator_record.txt`,
  `deviations.txt`, `sshd_journal.txt`, and `runs/` per run. The smoke is in
  `results_board_kws_path_smoke/`. The saved audio stays on the board.
