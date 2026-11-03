# Pinning the A72 governor does not remove A0's wander — 2026-11-02 (issue #67)

Pre-registered in `docs/preregistration-governor-pin.md` (#75, `9fbe445`),
registered on owner adjudication and merged before any measured window. The
tooling it registered was committed before the first window too: the analyzer
in #76 (`ea89fbf`) and the board script and driver hook in #77 (`d6409d6`).

The session ran 24 windows of 240 s: arm A0 under `policy4` `ondemand` (OD)
and `performance` (PF), in six blocks alternating OD PF PF OD and PF OD OD PF.
It ran on one boot of the board (2026-10-30 23:40:24 UTC), from
17:23:17.984Z to 19:59:59.304Z on 2026-11-02. All 24 windows sit inside one
continuous 9,626 s FNB58 capture logged at 100 samples/s on the bench host.
**All 24 windows are valid under the eleven registered checks.**

**Predictions:** P1, P2, P2b, P3, P4, P8 and P9 PASS. **P5 and P7 FAIL**, and
each is recorded as a finding. P6 returns `no_reading`.
**`governor_verdict`: `not_supported`.**

Power figures are **boundary 3, whole-device at the board DC input as wired;
host-integrated from FNB58 samples**. The operator re-recorded the chain for
this session as **supply → FNB58 → board**, with the STEMMA speaker **not
connected**. Boundaries 1 and 2 are NOT measured. **No difference reported here
is attributed to any subsystem.**

## Headline

**With the A72 cluster held at 2208 MHz for 100 % of every pinned window, A0
still wandered — by more than it did unpinned.**

- **The pin held exactly.** Every PF window spent a share of **1.000** of its
  `policy4` time at 2208 MHz (P3).
- **Pinned A0 did not repeat.** Its within-block pairs disagreed by
  **80.1–154.8 mW**, against a registered bound of 14.8 mW. Its twelve windows
  spanned **180.1 mW**, against a bound of 40.9 mW (P5).
- **The wander needs no frequency change.** The pinned arm's pairs disagree by
  80–90 mW even when the two windows are adjacent, about 398 s apart. So the
  pinned wander is not a product of the wider bracketing separation.
- **By the registered rule, the A72 governor is eliminated as the sole source
  of the wander at this timescale.** It is not shown to contribute nothing.

| Registered quantity | Threshold | Measured | |
|---|---|---|---|
| `a72_max_khz_share`, every PF window | ≥ 0.999 (P3) | **1.000** in all 12 | PASS |
| `u_OD`, the largest OD within-block pair | > 27.3 mW (P4) | **67.3 mW** (block 1) | PASS |
| `u_PF`, the largest PF within-block pair | ≤ 14.8 mW (P5) | **154.8 mW** (block 2) | FAIL |
| `R_PF`, the PF 12-window range | ≤ 40.9 mW (P5) | **180.1 mW** | FAIL |
| Mean `d_b` = mean(PF) − mean(OD) | < 0 (P7) | **+40.1 mW**, not resolved | FAIL |
| Registered floor `max(u_a + u_b, 2·SD(d_b)/√n, u_block)` | — | **154.8 mW** (`u_block` = `u_PF`) | — |

### The registered consequence, applied — not chosen

The registration fixed it in advance for `not_supported`: *"A0 wandered beyond
the stable-arm bound even with the governor pinned. The governor is
**eliminated as the sole source** of the wander at this timescale. It may still
contribute; the residual is reported as `u_PF` against `u_OD`. The candidate
list returns to what remains: thermal state, the uncontrolled A53 policy, and
whatever the excursions reflect."*

**#67 stays open.** It asks for a named, evidenced source with a demonstrated
lower floor, or for the residual shown irreducible at this boundary with this
instrument. This session establishes neither; it eliminates one candidate as
a sole cause.

**The standing floor for boundary-3 comparisons across windows stays
27.3 mW**, as registered. This design compares one arm with itself, so it earns
no floor between arms.

## Predictions

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| P1 | Every window valid under the eleven checks; ≥ 3 valid blocks | 24/24 valid; 6/6 blocks valid | **PASS** |
| P2 | ≥ 99 % of every window's samples ≥ 4.75 V | 100 % in all 24 | **PASS** |
| P2b | Every mark's snapshot ≤ 1.0 s | max 0.0374 s (48 marks) | **PASS** |
| P3 | Every PF window ≥ 99.9 % at 2208 MHz | 1.000 in all 12 | **PASS** |
| P4 | `u_OD` > 27.3 mW | 67.3 mW — see deviation 1 | **PASS** |
| P5 | `u_PF` ≤ 14.8 mW **and** `R_PF` ≤ 40.9 mW | 154.8 mW and 180.1 mW | **FAIL**, both clauses |
| P6 | Separation breakdown, reading rule fixed in advance | OD bracketing 67.3 / adjacent 16.1 mW | `no_reading` |
| P7 | Mean `d_b` < 0 | +40.1 mW | **FAIL** |
| P8 | DDR at one operating point ≥ 99.9 % of every window | min 0.99943 | **PASS** |
| P9 | ≤ 1,000,000 B in-window traffic each direction, every window | max 7,765 B rx / 7,432 B tx | **PASS** |

## Blocks

Mean power per window, W. In odd blocks OD brackets the block and PF is
adjacent; in even blocks the roles swap.

| Block | Orientation | w1 | w2 | w3 | w4 | OD pair (mW) | PF pair (mW) | `d_b` (mW) |
|---|---|---|---|---|---|---|---|---|
| 1 | OD PF PF OD | 3.2812 | 3.2852 | 3.3754 | 3.2139 | 67.3 (br) | 90.2 (adj) | +82.8 |
| 2 | PF OD OD PF | 3.2088 | 3.2176 | 3.2068 | 3.3636 | 10.8 (adj) | **154.8** (br) | +74.0 |
| 3 | OD PF PF OD | 3.2933 | 3.3243 | 3.2364 | 3.2465 | 46.8 (br) | 87.9 (adj) | +10.4 |
| 4 | PF OD OD PF | 3.3889 | 3.2362 | 3.2341 | 3.2496 | 2.1 (adj) | 139.3 (br) | +84.2 |
| 5 | OD PF PF OD | 3.2983 | 3.3254 | 3.2453 | 3.2810 | 17.3 (br) | 80.1 (adj) | −4.2 |
| 6 | PF OD OD PF | 3.3052 | 3.2757 | 3.2597 | 3.2170 | 16.1 (adj) | 88.2 (br) | −6.6 |

### The separation breakdown (P6)

| Condition | Bracketing pairs (~1,193 s) | max | Adjacent pairs (~398 s) | max |
|---|---|---|---|---|
| OD | 67.3, 46.8, 17.3 (n = 3) | **67.3 mW** | 10.8, 2.1, 16.1 (n = 3) | **16.1 mW** |
| PF | 154.8, 139.3, 88.2 (n = 3) | **154.8 mW** | 90.2, 87.9, 80.1 (n = 3) | **90.2 mW** |

- **P6's registered reading is `no_reading`.** The rule reads OD's maxima:
  "needs wider separation" requires the adjacent maximum ≤ 14.8 mW, and it is
  16.1 mW. "Not separation" requires it > 27.3 mW. Neither holds, so no reading
  is licensed, and none is made.
- **What the PF row shows, descriptively.** All three adjacent PF pairs
  disagree by 80–90 mW. For the pinned arm, the wander is present at the
  shorter separation, not only at the wider one. That is the separation
  confound #67 could only declare, now measured for one condition.
- **Switch carryover does not explain the PF adjacent pairs.** In each, the
  first window follows a condition switch and the second does not. The
  differences take both signs: the non-switch window is 90.2 mW higher in
  block 1 and 87.9 and 80.1 mW lower in blocks 3 and 5.

### Resolution

| Term | Value |
|---|---|
| Summed per-window budget `u_OD + u_PF` | 9.8 mW (5.18 + 4.65) |
| Scatter `2·SD(d_b)/√6` | 36.4 mW (SD 44.6 mW) |
| `u_block = max(u_OD, u_PF)` | 154.8 mW |
| **Floor** | **154.8 mW** |
| Mean `d_b` | +40.1 mW — **not resolved** |

P7's sign failed, and the difference it would have resolved is a quarter of
the floor. The registration says in advance that resolution is reported, not
predicted, because a wandering condition sits inside the rule.

## Windows as executed

Marks are `scripts/drift_mark.py` on the board clock;
`scripts/host_board_clock_offset.py` probed board−host before and after every
window (n = 2 each). The board's `CLOCK_MONOTONIC` rises continuously across
all 48 marks, 236,573.5 → 245,974.9 s: **one boot, no reset, no power loss.**

| Block | Pos | Cond | Start mark (UTC) | Length | u_offset | Spread | Mean power | Budget | A72 at 2208 MHz |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | OD | 17:23:17.984Z | 240.518 s | 0.1585 s | 0.0058 s | 3.2812 W | ± 4.95 mW | 0.060 |
| 1 | 2 | PF | 17:29:56.527Z | 240.442 s | 0.1318 s | 0.0010 s | 3.2852 W | ± 3.73 mW | 1.000 |
| 1 | 3 | PF | 17:36:33.981Z | 240.451 s | 0.1345 s | 0.0049 s | 3.3754 W | ± 3.99 mW | 1.000 |
| 1 | 4 | OD | 17:43:12.203Z | 240.507 s | 0.1547 s | 0.0155 s | 3.2139 W | ± 4.57 mW | 0.065 |
| 2 | 1 | PF | 17:49:50.650Z | 240.452 s | 0.1354 s | 0.0144 s | 3.2088 W | ± 4.38 mW | 1.000 |
| 2 | 2 | OD | 17:56:28.682Z | 240.502 s | 0.1598 s | 0.0166 s | 3.2176 W | ± 5.18 mW | 0.053 |
| 2 | 3 | OD | 18:03:07.368Z | 240.473 s | 0.1421 s | 0.0121 s | 3.2068 W | ± 4.34 mW | 0.059 |
| 2 | 4 | PF | 18:09:45.069Z | 240.420 s | 0.1352 s | 0.0043 s | 3.3636 W | ± 4.17 mW | 1.000 |
| 3 | 1 | OD | 18:16:23.258Z | 240.510 s | 0.1608 s | 0.0157 s | 3.2933 W | ± 4.93 mW | 0.058 |
| 3 | 2 | PF | 18:23:01.715Z | 240.493 s | 0.1385 s | 0.0325 s | 3.3243 W | ± 4.26 mW | 1.000 |
| 3 | 3 | PF | 18:29:39.116Z | 240.428 s | 0.1318 s | 0.0063 s | 3.2364 W | ± 4.05 mW | 1.000 |
| 3 | 4 | OD | 18:36:17.198Z | 240.537 s | 0.1564 s | 0.0084 s | 3.2465 W | ± 5.11 mW | 0.065 |
| 4 | 1 | PF | 18:42:55.825Z | 240.447 s | 0.1405 s | 0.0098 s | 3.3889 W | ± 4.18 mW | 1.000 |
| 4 | 2 | OD | 18:49:34.102Z | 240.512 s | 0.1569 s | 0.0100 s | 3.2362 W | ± 4.64 mW | 0.065 |
| 4 | 3 | OD | 18:56:12.742Z | 240.554 s | 0.1539 s | 0.0044 s | 3.2341 W | ± 4.70 mW | 0.065 |
| 4 | 4 | PF | 19:02:51.204Z | 240.472 s | 0.1410 s | 0.0019 s | 3.2496 W | ± 4.34 mW | 1.000 |
| 5 | 1 | OD | 19:09:29.678Z | 240.538 s | 0.1525 s | 0.0177 s | 3.2983 W | ± 4.78 mW | 0.058 |
| 5 | 2 | PF | 19:16:08.085Z | 240.447 s | 0.1409 s | 0.0084 s | 3.3254 W | ± 4.65 mW | 1.000 |
| 5 | 3 | PF | 19:22:46.060Z | 240.496 s | 0.1358 s | 0.0077 s | 3.2453 W | ± 3.98 mW | 1.000 |
| 5 | 4 | OD | 19:29:24.634Z | 240.550 s | 0.1655 s | 0.0178 s | 3.2810 W | ± 5.02 mW | 0.059 |
| 6 | 1 | PF | 19:36:03.044Z | 240.449 s | 0.1381 s | 0.0511 s | 3.3052 W | ± 4.06 mW | 1.000 |
| 6 | 2 | OD | 19:42:41.427Z | 240.572 s | 0.1607 s | 0.0004 s | 3.2757 W | ± 4.66 mW | 0.056 |
| 6 | 3 | OD | 19:49:20.454Z | 240.517 s | 0.1532 s | 0.0055 s | 3.2597 W | ± 4.23 mW | 0.063 |
| 6 | 4 | PF | 19:55:58.848Z | 240.456 s | 0.1413 s | 0.0067 s | 3.2170 W | ± 4.10 mW | 1.000 |

Every window is 240.420–240.572 s mark-to-mark, inside the registered
[230, 270] s.

**Per-window budget:** 0.113–0.161 % (± 3.73–5.18 mW). `2·u_offset/T` is
0.110–0.138 %, the gap fraction 0.002–0.028 %, and CRC-bad is 0 throughout.
The OD windows' offset uncertainty ran slightly higher (0.142–0.166 s against
PF's 0.132–0.141 s). That enters the budget as measured and is the smallest
floor term by a factor of 16.

## The two conditions (descriptive)

Not registered quantities beyond those above: n = 12 windows per condition.

| | OD (`ondemand`, default tunables — deviation 1) | PF (`performance`) |
|---|---|---|
| A72 mean frequency | 935–971 MHz | 2208 MHz |
| Range over 12 windows | 3.2068–3.2983 W (**91.5 mW**) | 3.2088–3.3889 W (**180.1 mW**) |
| Mean | 3.2537 W | 3.2938 W |
| Largest within-block pair | 67.3 mW | 154.8 mW |
| ≥ 4.0 W excursion duty | 0.000–0.116 % | 0.116–0.416 % |
| NPU active share | 0.992–0.993 | 0.992–0.994 |
| Thermal mean (range) | 56.0 °C (54.5–57.1) | 56.8 °C (55.9–57.8) |
| Spearman ρ, power vs thermal | 0.098 (n = 12) | 0.137 (n = 12) |

Two comparisons, no p-value. Neither condition shows a thermal association
with power at this n.

**A hypothesis — not tested here.** Across the three A0 configurations now
measured on this board, the wider wander goes with the higher A72 operating
point: PF at 2208 MHz spanned 180.1 mW here; #67's boot-tuned `ondemand` at
1,827–2,044 MHz spanned 196.2 mW; and this session's default-tuned `ondemand`
at 935–971 MHz spanned 91.5 mW. That is an association across three
configurations from two sessions, and only the governor was manipulated, here. The A72
operating point was not a registered condition of any of them, so it is
recorded only as a hypothesis.

## Findings

1. **Pinning the A72 governor does not remove A0's wander.** With `policy4` at
   2208 MHz for 100 % of every window, A0's within-block pairs disagreed by up
   to 154.8 mW and its windows spanned 180.1 mW. That is roughly ten times the
   repeatability C1000 showed in #67, and comparable to #67's unpinned A0
   (largest pair 120.6 mW, range 196.2 mW).
   **The governor is eliminated as the sole source of the wander at this
   timescale**, as registered.

2. **For the pinned arm, the wander is present between adjacent windows.**
   All three adjacent PF pairs disagree by 80–90 mW. #67 could not separate
   "A0 wanders" from "a wider separation wanders"; for the pinned condition,
   this design does, and the wander does not need the wider separation.

3. **Pinned A0 drew more, not less, on average** — mean `d_b` = +40.1 mW, P7
   FAIL, unresolved against a 154.8 mW floor. #67's association (lower-power A0
   windows had the A72 nearer its maximum) does not hold in that direction
   under manipulation. The direction is a finding; its size is not resolved.

4. **The unpinned arm's positive control ran under a different `ondemand` than
   #67's** (deviation 1). Its A72 averaged 935–971 MHz against #67's
   1,827–2,044 MHz. P4 still passed at 67.3 mW. Finding 1 does not depend on
   this: `performance` ignores the ondemand tunables, and the pin held.

5. **Integrity is total, so the wander is not a computation difference.** All
   24 runs completed. The offline recompute reproduced all **215,424**
   windows' logits bit for bit, with identical schedules, states and
   decisions. Every window, pinned or not, did bit-identical work.

## Deviations and disclosures

1. **The OD condition ran `ondemand` with kernel-default tunables, not the
   board's boot tuning.**
   - **What happened.** Writing `scaling_governor` re-initializes the
     governor's per-policy tunables. The first write to
     `policy4/scaling_governor` on this boot was the tooling smoke's
     `sudo-check`, at 16:42:49Z (the board's sudo log). From then on,
     `policy4`'s `ondemand` ran with `up_threshold` 95, `sampling_rate`
     10000 µs, `sampling_down_factor` 1 and `io_is_busy` 0.
   - **What the boot tuning is.** After the session, `policy0` — `ondemand`,
     never written this boot — read 25 / 200000 / 10 / 1. After the
     owner-approved reboot (2026-11-03 01:28Z, no governor write),
     **both** policies read 25 / 200000 / 10 / 1. So the boot tuning of
     `policy4` equals `policy0`'s, and #60 and #67 ran under it. That the
     session's own boot carried the same values is an inference: no boot-time
     setter was found, the image is unchanged, but `policy4` was not read on
     that boot before the first write.
   - **Measured consequence.** OD's A72 mean was 935–971 MHz, about half of
     #67's A0.
   - **Effect on the verdict: none.** No prediction is recomputed. P4 passed,
     but it controls a different `ondemand` than #67's. P3, P5 and the verdict
     concern PF, which `performance` makes independent of these tunables.
   - **Not caught by any registered check.** The eleventh check verifies the
     governor's **name** at both marks, not its tunables.

2. **The registered `restore` restored the governor's name, not its
   tunables.**
   - `policy4` was left on default-tuned `ondemand` after `SESSION_END`. It was
     not reverted by hand, because its boot values had not been recorded. The
     owner-approved reboot restored them, as above.
   - #41's restore had the same gap. The board rebooted after #41
     (2026-10-30), so #60 and #67 were not affected.
   - **For any later protocol that writes a governor:** snapshot the
     tunables before the first write and restore them, not only the name.

3. **Tooling smoke attempt 1 was void — operator error.** The host driver ran
   from a checkout at `7bd103c`, which predates the `GOV_CMD` hook. The old
   two-field parser bound the arm to the condition, `arm-start b0_w1 PF` failed
   on the board ("unknown arm PF"), and no governor step ran. `policy4` stayed
   `ondemand`, unwritten. Attempt 2 ran from a detached worktree at `d6409d6`,
   passed all eleven checks (window 240.461 s, PF share 1.000), and forced no
   tooling change. Neither attempt is data.

4. **The first session launch was refused before any board contact.** The
   bench shell (zsh) passed the 24-spec schedule as one argument; the
   driver's registered spec check refused it before `sudo-check`, with no
   ssh. The session was relaunched under `/bin/sh` at 17:22:28Z with the 24
   registered specs. This is the registered refusal working as designed.

5. **No operator ssh landed inside any window.** The board's sshd journal,
   read with `sudo` after `SESSION_END`, shows exactly one login inside each of
   the 24 windows, each within 2 s before its end mark: the end mark's own
   ssh. There is no other. This replaces #67's disclosure 1 with a clean
   record.

6. **The mixer guard's log is shared** with #60, #67 and the smoke. **For this
   session alone:** 0 reasserts; `finish` reported no control changed.

7. **The ES8388 enumerated as card 1** this boot; every script resolves it by
   name.

## Coverage — NOT measured

- **Boundary 1 (inference-only energy): NOT measured. Boundary 2 (subsystem
  energy): NOT measured.** No difference is attributed to the CPU, the NPU,
  the DDR, the card or anything else.
- **Mechanism within the manipulation: NOT separated.** `performance` changes
  both the A72 frequency trajectory and `ondemand`'s activity.
- **Boot-tuned `ondemand` as a condition: NOT measured in this session**
  (deviation 1). The A72 operating point as a variable: **NOT manipulated**;
  the cross-session association above is a hypothesis.
- **The A53 policy (`policy0`): NOT controlled** — `ondemand`, boot-tuned,
  throughout.
- **DDR, NPU, GPU and VOP governors: NOT controlled.** Recorded; P8 checks the
  DDR.
- **Arms other than A0: NOT measured.** #66 is not answered.
- **The 600 s timescale hypothesis (#67 finding 5): NOT tested.**
- **Per-inference energy: NOT measured.** Every figure is average power ×
  duration.
- **Instrument calibration and meter self-consumption: NOT characterized.**
- **Ambient temperature: NOT measured.** Thermal zones step ~0.923 °C.
- **Sub-second alignment: not claimed.**
- **The source of the ≥ 4.0 W excursions: still NOT identified** (open since
  #56).
- **Detection accuracy: not re-measured.** Logits are bit-identical, so
  Stage 4's ledger carries over.

## Provenance

- **Code:** run commit `d6409d6` on host and board, both tracked trees clean.
  The host ran from a detached worktree at that commit.
  - Pre-registration: `9fbe445` (#75).
  - Analyzer: `ea89fbf` (#76).
  - Board script and driver hook: `d6409d6` (#77).
- **Board:** Radxa ROCK 4D SPI (RK3576, 6 GB, hw rev 1.1), Debian 12.13, kernel
  `6.1.84-13-rk2410-nocsf`.
  - **One boot** (`uptime -s` 2026-10-30 23:40:24 UTC), the same boot as #60
    and #67. Load 0.00 before. Thermal zones 50.8–53.6 °C before.
  - **Governors:** `policy4` per window as registered (24 writes, all read
    back; the log has 25 lines with the trapped restore). `policy0`
    `ondemand`. NPU, GPU, VOP and DMC at their defaults.
  - **Audio:** ES8388 on card 1. User audio units stopped 16:34Z and held by
    one keeper ssh; restarted after the session. Mixer applied and guarded.
    ADC check at 16:34Z: RMS 5.79 LSB, peak 20, non-zero fraction 0.956.
  - **Peripherals,** identical to #67: Wi-Fi AIC8800D80, optical mouse,
    Synaptics touchpad, IBM keyboard and UltraNav hub, reSpeaker XVF3800, USB
    hub. STEMMA speaker **not connected**. CPUs: pipeline and capture pinned to
    4–7.
- **Model and runtime:** `artifacts/kws_logits_rk3576.rknn` SHA256
  `d8f1bd2e…f2249`; librknnrt 2.3.2 SHA256 `d31fc19c…738e8`; capture
  `artifacts/ea_capture` SHA256 `4efda832…4670`; frozen Stage 4 detector
  parameters SHA256 `2c277491…eedac` — unchanged since #67.
- **Instrument:** FNIRSI FNB58, VID:PID 2e3c:5558, serial `0ACE09F574F1`,
  inline at the board DC input.
  - Chain re-recorded by the operator before the first window as
    **supply → FNB58 → board**.
  - 962,644 samples over 9,625.91 s = 100.005 samples/s.
  - 240,661 packets, **0 CRC-bad**.
- **Bench host:** macOS, with `caffeinate -dimsu` held for the whole session.
  The logger ran under a scratch venv with `hidapi==0.15.0`.
- **Analysis:** `scripts/governor_pin_analyze.py`, with registered constants,
  in the pinned container `rkbase:latest`
  (`sha256:ecd5df33c90a6100f1220d223432ee0c8239dd2f8d2ad71b6230ca11835c4a00`):
  24 `window` invocations, then `report`.
- **Evidence** (gitignored, on the host), `results_board_kws_gov/`:
  - the capture, `session_capture.jsonl`;
  - the 48 instrumented marks, `marks.jsonl`, and the governor log,
    `governor.jsonl`;
  - per-window offsets and analyzer output; `report.json`;
  - `session.log`, `session_refused_zsh.log` and `schedule.txt`;
  - `operator_record.txt`, `deviations.txt` and `sshd_journal.txt`;
  - `runs/` — per run `live_run.json`, `recompute.json`, `capture_meta.json`,
    `windows.jsonl` and `events.jsonl`.

  The smoke is in `results_board_kws_gov_smoke/` (attempt 2) and
  `results_board_kws_gov_smoke_attempt1_void/`. The saved audio
  (`capture.wav`) stays on the board.
