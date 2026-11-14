# Consolidated ROCK 4D baseline — 2026-11-14 (issue #107)

Pre-registered in `docs/preregistration-rock4d-baseline.md` (commit 4f97ec2,
merged before any measured window). The session ran from that commit on host
and board, 17:05:07Z to 17:46:20Z, on one boot, inside one continuous 2516 s
FNB58 capture. All six windows are **valid as registered**, the session is
**`baseline_complete`**, and predictions **P1–P7 all PASS**. No re-run was
used.

The executable configuration is `configs/baseline-rock4d.json` (SHA256
`d9f58f50…7016e`). The machine-readable result is
`docs/baseline/rock4d-baseline-summary.json`.

Read every figure with its label:

- Latency is **synchronous call wall time** through RKNNLite from Python,
  never NPU execution time.
- Throughput is **closed loop, one stream, one process**.
- Power is **boundary 3: whole-device at the board DC input as wired**.
- Energy per inference is **whole-device**, in two forms. Neither is NPU
  energy.
- Accuracy is top-1 on a fixed 1000-image ImageNetV2 subset, not ImageNet
  validation accuracy.

## Headline

MobileNetV2 on the RK3576 NPU, core mask 0, submitter pinned to CPUs 4-7:

| Quantity | fp16 | int8 |
|---|---|---|
| Inference latency, median | **10.02 ms** | **8.98 ms** |
| Inference latency, p90 / p95 / p99 | 11.41 / 11.88 / 13.80 ms | 10.10 / 10.46 / 12.37 ms |
| Throughput | **93.7 inferences/s** | **105.4 inferences/s** |
| Whole-device power under load | **3.705 W** | **3.604 W** |
| Energy per inference, whole-device | **39.6 mJ** | **34.2 mJ** |
| Energy per inference, above idle | **15.9 ± 0.6 mJ** | **13.2 ± 0.5 mJ** |
| Top-1 accuracy (1000 images) | **53.1 %** [50.0, 56.2] | **52.5 %** [49.4, 55.6] |
| Vendor control, average call | 4.48 ms | 2.38 ms |

Idle whole-device power was **2.212 W**. Host fp32 accuracy on the same
images is 53.1 %.

About 60 % of the whole-device energy per inference is the idle floor: the
board draws 2.2 W whether or not it infers. The above-idle figure removes that
floor and is the cost of running the workload, still measured at the DC input.

## Predictions

| | Rule (pre-registered) | Evidence | Result |
|---|---|---|---|
| P1 | 2.0 W ≤ idle mean power ≤ 4.0 W | 2.212 W | **PASS** |
| P2 | each load window exceeds its same-pass idle by more than `max(u_a + u_b, u_repeat)` | +1.361 to +1.510 W against a 0.056 W floor | **PASS** |
| P3 | board fp16 top-1 = host fp32 top-1 on ≥ 99.0 % | 996/1000 = 99.6 % | **PASS** |
| P4 | \|board fp16 accuracy − host fp32 accuracy\| ≤ 0.02 | 0.000 | **PASS** |
| P5 | int8 throughput exceeds fp16 in both passes | 105.97 vs 91.74; 104.89 vs 95.69 | **PASS** |
| P6 | int8 whole-device energy per inference below fp16's | 34.19 vs 39.55 mJ | **PASS** |
| P7 | every window: coverage ≥ 99 %, CRC-bad ≤ 0.1 %, ≥ 99 % of samples ≥ 4.75 V | coverage ≥ 99.975 %, 0 CRC-bad, v_min 5.146 V | **PASS** |

## Windows as executed

Order as registered: idle, fp16, int8, then int8, fp16, idle.

| Window | Length | Inferences | Mean power | Budget u | Throughput | Energy / inference | SoC zones before → after |
|---|---|---|---|---|---|---|---|
| p1 idle | 300.000 s | — | 2.1841 W | ± 0.0024 W | — | — | 43.5–46.2 → 40.7–41.6 °C |
| p1 fp16 | 299.999 s | 27 522 | 3.6940 W | ± 0.0045 W | 91.74 /s | 40.27 mJ | 44.4–46.2 → 55.5–58.2 °C |
| p1 int8 | 299.998 s | 31 791 | 3.6072 W | ± 0.0044 W | 105.97 /s | 34.04 mJ | 50.8–53.6 → 57.3–60.1 °C |
| p2 int8 | 299.993 s | 31 466 | 3.6013 W | ± 0.0037 W | 104.89 /s | 34.33 mJ | 52.7–54.5 → 59.2–61.9 °C |
| p2 fp16 | 299.991 s | 28 705 | 3.7162 W | ± 0.0037 W | 95.69 /s | 38.84 mJ | 53.6–56.4 → 60.1–63.8 °C |
| p2 idle | 300.000 s | — | 2.2400 W | ± 0.0025 W | — | — | 52.7–55.5 → 43.5–45.3 °C |

The budget is #56's `2·u_offset/T + gap fraction + CRC-bad fraction`:
0.100–0.122 % per window, dominated by clock alignment (offset uncertainty
0.145–0.154 s over 300 s, the larger of each window's two probes). Coverage was 99.975–99.997 %; no packet failed its
CRC in 62 895.

### Repeatability, and what it does to the uncertainty

| Arm | Pass 1 | Pass 2 | Pass difference |
|---|---|---|---|
| idle | 2.1841 W | 2.2400 W | **55.9 mW** |
| fp16 | 3.6940 W | 3.7162 W | 22.2 mW |
| int8 | 3.6072 W | 3.6013 W | 5.9 mW |

`u_repeat` is **55.9 mW**, set by the idle arm. It is 12–23× the per-window
budget, as #60 found: the budget bounds one window, not a difference between
windows. Every power difference here is judged against 55.9 mW.

The same applies to energy per inference. The instrument budget is
± 0.04–0.05 mJ per window, but the two passes differ by far more:

| Arm | Pass 1 | Pass 2 | Mean | Pass difference |
|---|---|---|---|---|
| fp16, whole-device | 40.27 mJ | 38.84 mJ | 39.55 mJ | 1.43 mJ (3.6 %) |
| int8, whole-device | 34.04 mJ | 34.33 mJ | 34.19 mJ | 0.30 mJ (0.9 %) |
| fp16, above idle | 16.46 mJ | 15.43 mJ | 15.94 mJ | 1.03 mJ |
| int8, above idle | 13.43 mJ | 12.98 mJ | 13.20 mJ | 0.45 mJ |

**Quote the whole-device figures with their pass difference, not with the
± 0.05 mJ budget.** The registered uncertainty of the above-idle figures is
the floor scaled to one inference: ± 0.61 mJ (fp16) and ± 0.53 mJ (int8).
With two passes, no confidence interval is claimed for any of these.

## Latency

`inference_us` over the in-window calls. No call is excluded.

| | n | Median | p90 | p95 | p99 | Min | Max |
|---|---|---|---|---|---|---|---|
| fp16, pooled | 56 227 | 10.02 ms | 11.41 | 11.88 | 13.80 | 9.13 | 128.79 |
| fp16, pass 1 | 27 522 | 10.84 ms | 11.49 | 12.11 | 13.71 | 9.33 | 56.59 |
| fp16, pass 2 | 28 705 | 9.76 ms | 11.05 | 11.26 | 13.85 | 9.13 | 128.79 |
| int8, pooled | 63 257 | 8.98 ms | 10.10 | 10.46 | 12.37 | 8.04 | 60.21 |
| int8, pass 1 | 31 791 | 9.03 ms | 10.02 | 10.61 | 12.45 | 8.04 | 60.21 |
| int8, pass 2 | 31 466 | 8.94 ms | 10.15 | 10.27 | 12.29 | 8.18 | 52.69 |

The whole timed iteration (copy → call → argmax) had medians of 11.04 and
9.96 ms (fp16) and 9.23 and 9.15 ms (int8); throughput is the reciprocal of
that plus the loop's own bookkeeping.

**Golden protocol** (project defaults: 30 warm-up + 200 measured × 3 runs,
an invocation plus a repeat, one stored image):

| | Run medians | Run p90 | Run p99 | Validation | Peak RSS |
|---|---|---|---|---|---|
| fp16 | 10.12–10.48 ms | 11.28–11.49 ms | 13.03–14.51 ms | 1200/1200 within atol 0.1 | 95 380 KiB |
| int8 | 8.94–9.36 ms | 10.01–12.33 ms | 10.98–13.77 ms | 0/1200, as registered | 87 452 KiB |

p99 at 200 samples rests on the top two or three calls of a run.

**Vendor control** (unmodified `rknn_benchmark`, 200 loops, no Python in the
path): fp16 **4.48 ms**, int8 **2.38 ms** average.

## Accuracy

| Arm | Top-1 | Wilson 95 % | Agreement with host fp32 top-1 |
|---|---|---|---|
| Host fp32 (ORT, reference) | 531/1000 = 53.1 % | [50.0, 56.2] | — |
| Board fp16 | 531/1000 = 53.1 % | [50.0, 56.2] | 996/1000 = 99.6 % |
| Board int8 | 525/1000 = 52.5 % | [49.4, 55.6] | 854/1000 = 85.4 % |

fp16 flipped no answer in either direction against the host. fp16 against
int8, paired: 28 images only fp16 got right, 22 only int8, exact McNemar
p = 0.48. Every image's top-1 was identical on every call, in both arms:
63 768 fp16 calls and 71 753 int8 calls across the two passes.

This reproduces #38 exactly, on a different boot, a different day, with the
submitter pinned and the corpus in memory.

## Findings

1. **The baseline exists as one coherent record.** Latency, throughput,
   power, energy per inference, accuracy and versions come from the same
   process runs on one boot, under one configuration file whose digest every
   arm recorded.
2. **int8 is cheaper per inference, mostly because it is faster.** It drew
   0.10 W less than fp16 under load (3.604 vs 3.705 W, above the 55.9 mW
   floor) and completed 12.5 % more inferences per second. Whole-device
   energy per inference fell 13.6 % (39.6 → 34.2 mJ); above idle it fell
   17 % (15.9 → 13.2 mJ). int8's worst pass (34.33 mJ) is still below fp16's
   best (38.84 mJ).
3. **The Python path hides most of int8's speed.** Through RKNNLite the
   median call is 10.02 vs 8.98 ms, a ratio of 1.12×. Through the vendor
   binary it is 4.48 vs 2.38 ms, 1.88×. About 5.5–6.6 ms of every Python call
   is not the runtime call. Throughput and energy per inference here are
   therefore properties of this Python submission path, not of the NPU: #38's
   finding 4, now with an energy consequence.
4. **fp16 latency moved between passes while pinned.** Its median was
   10.84 ms in pass 1 and 9.76 ms in pass 2, an 11 % shift that carried
   throughput from 91.7 to 95.7 /s and energy per inference from 40.3 to
   38.8 mJ. int8 moved 1 %. Pinning the submitter to the A72 cluster did not
   remove the mode behaviour #24 and #44 described. The cause was not
   investigated here; it is the largest contributor to the fp16 pass
   difference.
5. **Idle is not one number at this boundary.** The two idle windows differ by
   55.9 mW. The second followed 25 minutes of load and began 9 °C warmer.
   Temperature is a candidate, not a finding: #67 closed this wander as
   irreducible with this instrument.
6. **Accuracy is stable under sustained load.** Not one of 135 521 calls
   changed an image's top-1 as the SoC warmed from 44 °C to 64 °C.

## Deviations and disclosures

- **No window failed validity and nothing was re-run.**
- **No login reached the board while an arm ran.** The board's sshd log shows
  130 accepted logins during the session and none inside any arm's span. The
  nearest preceded a loop start by 0.9 s, which is 30.9 s before that window
  opened; the nearest following came 22 s after an arm ended.
- **A 0.39 s clock step, outside every window.** The measured board-minus-host
  offset was 0.556–0.636 s through the first five windows and 0.228–0.243 s
  for the sixth. It changed between the probe at 17:38:12Z and the one at
  17:38:46Z, in the gap between windows. Which clock stepped is unread. Each
  window's own two probes agree to within 0.037 s, and every arm's wall and
  monotonic clocks agree to within the registered 5 ms.
- **Thermal steady state was not reached.** Load windows began at 44–56 °C
  and ended at 56–64 °C. The windows are 300 s; no plateau is claimed.
- **DDR frequency was uncontrolled, as registered.** The DMC read 2736 MHz at
  the start of every load window and 534 MHz at idle; these are snapshots at
  the arm's edges, not a residency.
- **The load arm's peak RSS (1 258 944–1 275 784 KiB) is the in-memory corpus**, not a
  model footprint. The golden invocations' 87 452–95 380 KiB is the figure for a
  single-image process.
- **The golden int8 invocations exited non-zero**, as the pre-registration
  expected: atol 0.1 is derived from the fp16 simulator and does not bound
  int8 (#38). Their 1200 latency samples are complete.
- **The board lost power after the smoke**, before this session, without an
  orderly shutdown (disclosed in the pre-registration). This session's boot
  began 06:06:35Z and was unbroken through the session, with zero power-key
  events before and after.
- **Analysis ran in the pinned container from the run-commit worktree**, with
  the main checkout's `.git` mounted read-only at its host path so the
  analyzer could record the commit. `make baseline-analyze` from a full
  checkout does the same without the extra mount.
- **Peripherals attached, fixed for the session:** AIC8800D80 Wi-Fi (the only
  network link; `end0` down), reSpeaker XVF3800 (idle), a Terminus USB hub,
  a Plantronics C320-M headset. The inline chain is operator-stated:
  supply → FNB58 → board.
- **Idle here is about 0.8 W below #56's idle** (2.97–3.00 W). The peripheral
  set differs and no keeper ssh session is held. The two are not comparable
  conditions.

## Coverage — NOT measured

- **NPU execution time.** Every latency is synchronous call wall time. The
  vendor figure excludes Python but still includes binding and scheduling.
- **Boundary 1 (inference-only energy) and boundary 2 (per-rail energy).** The
  board has no rail current sensing. "Above idle" is a whole-device
  difference.
- **No TOPS, FPS-per-watt, or MLPerf result is derived.**
- The accepted NPU core mask; the requested mask (0) is recorded.
- Instrument absolute calibration and meter self-consumption (part of the
  boundary as wired).
- Ambient temperature; thermal steady state; throttling.
- Batching, multi-stream or offline throughput; any other model.
- Energy per inference through the vendor binary or any non-Python path.
- The cause of the fp16 latency shift between passes (finding 4).
- int8 fidelity against a properly derived int8 tolerance; ImageNet
  validation accuracy; accuracy beyond top-1.

## Software versions

| Component | Version |
|---|---|
| Board | Radxa ROCK 4D SPI (RK3576, 8 cores, 6 065 600 kB RAM) |
| OS | Debian GNU/Linux 12 (bookworm) |
| Kernel | `6.1.84-13-rk2410-nocsf` (`#13 SMP Mon Dec 8 13:41:43 UTC 2025`), package `linux-image-6.1.84-13-rk2410-nocsf=6.1.84-13` |
| U-Boot | `u-boot-radxa-rk3576=2017.09-62-12b7493`; firmware `ddr-v1.10-9071d8ccd4, bl31-v1.19` (kernel command line) |
| NPU driver | RKNPU driver v0.9.8 |
| NPU runtime | librknnrt 2.3.2 (`429f97ae6b@2025-04-09T09:09:27`), `/usr/lib/librknnrt.so`, SHA256 `d31fc19c…738e8` |
| Python | 3.11.2 (`python3.11=3.11.2-6+deb12u9`) |
| Python packages | `rknn-toolkit-lite2==2.3.2`, `numpy==1.26.4`, `psutil==7.2.2`, `ruamel.yaml==0.19.1`, `pip==26.2.2`, `setuptools==66.1.1` |
| libc / systemd | `libc6=2.36-9+deb12u13`, `systemd=252.39-1~deb12u1` |
| Wi-Fi | `aic8800-usb-dkms=4.0+git20250410.b99ca8b6-5` |
| Model conversion | rknn-toolkit2 2.3.2 (compiler `e045de294f@2025-04-07T19:48:25`), target rk3576 |
| Vendor binary | `rknn_benchmark` from airockchip/rknn-toolkit2 v2.3.2 (`42aa1d42…`), unmodified, SHA256 `abdf4ced…f2da` |
| Governors | `ondemand` on both CPU policies; DDR, NPU and GPU devfreq at boot defaults |

All 1902 installed Debian packages are digested in the summary
(`versions.dpkg_all_sha256`), with the kernel, firmware, Radxa and Rockchip
packages listed in full.

## Reproduce

    make build                                   # pinned analysis container
    make mobilenetv2 mobilenetv2-corpus mobilenetv2-i8 mobilenetv2-refs
    # ship the artifacts to the board, check out the same commit there, then:
    ssh radxa@<board> 'cd rk3576-harness && scripts/baseline_board.sh preflight'
    python scripts/fnb58_logger.py --out results_board_baseline/session_capture.jsonl &   # bench venv, hidapi==0.15.0
    make baseline-session                        # six windows, golden, vendor, versions, pull
    # stop the logger with SIGINT, then:
    make baseline-analyze                        # -> results_board_baseline/summary.json

RKNN exports are not byte-reproducible, so a rebuilt `.rknn` will not match
the configured digest; preflight then refuses, by design. Reproducing this
record exactly needs the two registered `.rknn` files.

## Provenance

- **Code:** `main` at 4f97ec2 on host and board. Board synced by git bundle;
  its tree was clean for every arm (`git_dirty: false` in each record). The
  host driver ran from a detached worktree at 4f97ec2, 0 modified files.
- **Configuration:** `configs/baseline-rock4d.json`, SHA256
  `d9f58f501cb8f77ce0c182ac3b1fab640360ebfdefe2af1dacd04bd3e917016e`,
  recorded by every arm and matched by the analyzer.
- **Models and corpus:** fp16 `36af7838…d72b2`, int8 `a943fa37…f71ac`, corpus
  `76d6de64…5dbaa`, labels `736f4fe3…3ee0`, host logits `04103223…3931`,
  golden input `a7b697c2…19efa` and reference `e4b8d660…3943b`. All verified
  on the board by preflight and again by each load arm.
- **Boot:** one, id `fcb15880-ffcf-48cf-aa97-024ab66c7978`, began
  2026-11-14 06:06:35Z.
- **Instrument:** FNIRSI FNB58, VID:PID 2e3c:5558, serial `0ACE09F574F1`.
  Capture 17:04:43Z–17:46:39Z, 2516.0 s, 62 895 packets, 251 580 samples
  (100.0 samples/s), 0 CRC-bad. Logger under a scratch venv (Python 3.15.2,
  `hidapi==0.15.0`), `caffeinate -dimsu` held throughout.
- **Analysis:** `scripts/baseline_analyze.py report` in `rkbase:latest`
  (`sha256:4905c586…4a48`, linux/amd64, Python 3.10.12, numpy 1.26.4) at
  4f97ec2, clean.
- **Evidence:** raw evidence is gitignored and stays on the bench host in
  `results_board_baseline/` (76 MB) and as
  `evidence/rock4d-baseline-107.tgz` (SHA256 `057c8062…3249`). Every file's
  SHA256 is committed in `docs/baseline/rock4d-baseline-evidence.sha256`.
