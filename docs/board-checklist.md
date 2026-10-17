# Board-arrival integration checklist (ROCK 4D / RK3576)

Work top to bottom; every step produces committed evidence before the next.

## 1. Physical + OS bring-up

- [ ] Inspect board: confirm silkscreen hw revision (expect 1.1) and RAM size
      advertised 6 GB — verify with `MemTotal` after boot.
- [ ] Flash the official Radxa Debian image for ROCK 4D (vendor kernel —
      required for NPU driver compatibility). Record image filename + SHA256.
- [ ] First boot, network up, `apt-get update` succeeds.
- [ ] Run `bash scripts/device_probe.sh board_evidence` and commit the summary
      (device-tree model, kernel, MemTotal, /dev/rknpu* presence, dmesg excerpt).

## 2. Vendor NPU smoke test (gate B1)

- [ ] Run the official Radxa RK3576 NPU demo
      (https://docs.radxa.com/en/rock4/rock4d/application-dev/npu/npu-test).
- [ ] Record stdout, librknnrt version, driver version, image version.
- [ ] Failure here is a driver/firmware investigation, **not** benchmark data.

## 3. Our model on the NPU (gates B2–B3)

- [ ] `python3 -m venv --system-site-packages .venv` and install
      `rknn-toolkit-lite2==2.3.2` (match the conversion toolkit version).
- [ ] Copy `artifacts/small_cnn_rk3576.rknn` + `input.npy` + `reference.npy`
      + `tolerance_justification.json` to the board (keep the `artifacts/`
      layout); verify SHA256 against `model_manifest.json` / conversion log.
      Without the justification file, board summaries fall back to a
      "heuristic defaults" note — and a stale one fails the rknn run loudly.
- [ ] `.venv/bin/python scripts/benchmark.py --backend rknn`
      (default NPU-path tolerances atol=2e-3 / rtol=0.05, justified in
      `artifacts/tolerance_justification.json`; exceeding them is a finding
      to investigate, not a cue to widen them).
- [ ] Confirm: finite outputs, within tolerance, 3 runs recorded, raw JSONL kept.
- [ ] Record repeat-run variation; run once more after a cold boot.

## 4. Reporting

- [ ] Add board summary to `docs/` with full provenance (board image, kernel,
      librknnrt, rknn-toolkit-lite2 versions, hashes).
- [ ] Keep host-vs-board comparisons qualitative; latency semantics differ
      (see `docs/methodology.md`).
