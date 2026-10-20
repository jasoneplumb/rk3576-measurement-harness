# Board-arrival integration checklist (ROCK 4D / RK3576)

Work top to bottom; every step produces committed evidence before the next.

Progress and evidence: see `docs/results-board-baseline.md` (2026-10-20).

## 1. Physical + OS bring-up

- [x] RAM verified: MemTotal 6,065,600 kB (≈6 GB as advertised).
- [x] Silkscreen hw revision visually confirmed 2026-10-20: reads **1.12**
      (board was advertised as 1.1 — recorded as-is; no functional
      discrepancy observed).
- [x] Vendor Debian 12 image running (kernel `6.1.84-13-rk2410-nocsf`).
- [ ] Image filename + SHA256 not recorded (board was flashed before this
      checklist ran).
- [x] Network up at 192.168.1.210; `apt-get update` succeeds.
- [x] `device_probe.sh` run; evidence summarized in results doc. Note: no
      `/dev/rknpu*` on this kernel — NPU is a DRM device (probe updated).

## 2. Vendor NPU smoke test (gate B1)

- [x] Official Radxa YOLOv5 demo ran; detections match docs sample.
- [x] Recorded: demo librknnrt 2.3.2, system librknnrt 2.3.0, driver 0.9.8.

## 3. Our model on the NPU (gates B2–B3)

- [x] venv with `rknn-toolkit-lite2==2.3.2` (required `sudo apt-get install
      python3-venv` first; `--system-site-packages` not needed — numpy came
      from pip).
- [x] Artifacts copied with SHA256 verification (tar-over-ssh; board has no
      rsync by default).
- [x] `benchmark.py --backend rknn` — run detached (`nohup`) so Wi-Fi drops
      cannot truncate a run.
- [x] 1200/1200 samples finite and within atol=2e-3; max_abs_error 4.6194e-6
      on every sample — identical to the oracle's emulated fp16 deviation.
- [x] Repeat-run variation recorded (two invocations, six runs, ~2.5% median
      spread).
- [x] Cold-boot repeat (2026-10-20): medians 1144.3–1150.4 µs, inside the
      warm-session envelope; identical max_abs_error on all 600 samples.

## 4. Reporting

- [x] `docs/results-board-baseline.md` with full provenance (kernel,
      librknnrt 2.3.0 vs toolkit 2.3.2 mismatch noted, driver 0.9.8, hashes).
- [x] Host-vs-board comparison kept qualitative (different runtimes, wrapper
      semantics, silicon).

## 5. Follow-ups

- [x] librknnrt aligned to 2.3.2 (2.3.0 backed up as
      `librknnrt.so.2.3.0.bak`); re-run bit-identical outputs, medians just
      below the 2.3.0 envelope. Summaries now record the loaded runtime's
      path + SHA256 (`runtime_library`).
- [x] Image identity recorded from `/etc/radxa_image_fingerprint` (rsdk
      `radxa-rk3576` bookworm KDE, 2026-01-13). Original `.img` SHA256
      unavailable — file not retained.
- [x] hw revision silkscreen confirmed: 1.12 (advertised 1.1; see §1).
- [x] Wi-Fi power-save off persisted via
      `/etc/NetworkManager/conf.d/wifi-powersave-off.conf`; idle system
      suspend disabled by operator.
