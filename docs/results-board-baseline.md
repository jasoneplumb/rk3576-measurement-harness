# Board baseline results — RK3576 NPU (gates B1–B3) — 2026-10-20

First measurements on the physical Radxa ROCK 4D. `inference_us` remains
**synchronous RKNN-Lite2 call wall time** — it includes Python binding,
NCHW→NHWC input conversion (the runtime warned it converts our NCHW buffer
per call), scheduling, and driver overhead. It is not pure NPU execution time.

## Board identity (device probe)

- Device-tree model: `Radxa ROCK 4D SPI`; compatible
  `radxa,rock-4d-spi radxa,rock-4d rockchip,rk3576`
- Silkscreen hardware revision: **1.12** (visually confirmed 2026-10-20;
  the board was advertised as rev 1.1)
- Image identity (`/etc/radxa_image_fingerprint` + `/etc/rsdk/config.yaml`):
  rsdk-built `radxa-rk3576` bookworm **KDE edition**, build
  2026-01-13T08:22:11Z, arm64. The original `.img` SHA256 is unrecorded
  (file not retained).
- MemTotal 6,065,600 kB (consistent with advertised 6 GB); 4×Cortex-A72 +
  4×Cortex-A53 (RK3576 topology)
- OS: Debian 12 bookworm (vendor image), kernel `6.1.84-13-rk2410-nocsf`,
  Python 3.11.2
- NPU: platform device `27700000.npu`, `DRIVER=RKNPU`, compatible
  `rockchip,rk3576-rknpu`, devfreq present. **No `/dev/rknpu*` node** — this
  kernel exposes the NPU via DRM render nodes (probe script updated).

## B1 — official Radxa NPU demo ✅

`rk3576_rknn_yolov5_demo` (vendor download) ran on the NPU; detections match
the vendor docs sample exactly (`person 0.880`, `bus 0.705`, …, `out.png`
written). Demo bundles librknnrt 2.3.2.

## B2/B3 — our model on the NPU ✅

- Stack: rknn-toolkit-lite2 **2.3.2** (pip, venv) over system **librknnrt
  2.3.0** (`/usr/lib`), RKNN driver **0.9.8**; model compiled by toolkit
  2.3.2, target RKNPU f2. Note the runtime (2.3.0) is older than the
  compiler (2.3.2); the model loaded and ran, but matching 2.3.2 runtime is
  a known follow-up.
- Artifacts copied with SHA256 verification (`small_cnn_rk3576.rknn`
  `327a5216…7489d3`, input `16f26429…357c44`, reference `d1543895…73ec7d`);
  code tree at release v0.2.0 (`836f429`).
- Protocol: 30 warm-up + 200 measured × 3 runs × 2 independent invocations
  = 1200 samples; tolerances atol=2e-3 / rtol=0.05 from the locally generated
  justification (`artifacts/` is never committed; regenerate with
  `make oracle` — the values are also embedded in each summary's
  `tolerance_basis` and quoted in `docs/methodology.md`).

### Correctness — exact match with the host FP16 emulation

All 1200 samples within tolerance. **Every sample's `max_abs_error` is
4.6194e-6 — bit-identical to the oracle's emulated FP16 deviation measured
on the host** (`fp16_emulation_max_abs_dev` in
`artifacts/tolerance_justification.json`). The NPU output is deterministic
across all samples, and the atol=2e-3 gate holds with ~433× headroom. This
is strong evidence the deployed fp16 pipeline computes what the emulation
models, for this model and input.

### Inference-call wall time (not NPU execution time)

| Invocation | librknnrt | Run medians (µs) | p95 run0 (µs) | within-invocation spread |
|---|---|---|---|---|
| 1 | 2.3.0 | 1131.5 / 1138.7 / 1140.6 | 1235 | 9.1 µs |
| 2 | 2.3.0 | 1139.2 / 1151.7 / 1160.2 | 1253 | 21.0 µs |
| 3 (cold boot) | 2.3.0 | 1150.4 / 1149.8 / 1144.3 | 1243 | 6.1 µs |
| 4 | 2.3.0 | 1153.4 / 1156.9 / 1155.8 | 1294 | 3.5 µs |
| 5 (runtime aligned) | 2.3.2 | 1125.2 / 1125.8 / 1129.2 | 1262 | 4.0 µs |

Six-run median spread (invocations 1–2): 28.7 µs (~2.5%). The cold-boot
invocation (fresh reboot, ~45 s settle, load average ≈0.15) landed inside
that envelope with the same uniform max_abs_error (4.6194e-6 on all 600
samples), so no cold-start effect on correctness or latency was observed at
this model size.

Stage medians: preprocess ≈22 µs, postprocess ≈41 µs (A53/A72-class CPU;
compare 3/6.4 µs on the x86 host), total ≈1.2 ms per call.

### Runtime alignment (2026-10-20)

`/usr/lib/librknnrt.so` was upgraded 2.3.0 → 2.3.2 (the demo-bundled build;
2.3.0 backed up as `librknnrt.so.2.3.0.bak`) to match the model's compiler
version. Findings:

- **RKNNLite hard-loads `/usr/lib/librknnrt.so` by absolute path and ignores
  `LD_LIBRARY_PATH`** — an attempted non-invasive override silently ran on
  2.3.0 (kept as invocation 4). This motivated the new `runtime_library`
  summary field (loaded path + SHA256), because the pip package version
  (2.3.2) does not identify the loaded runtime.
- Outputs under 2.3.2 are bit-identical to all 2.3.0 invocations (same
  uniform 4.6194e-6 deviation on all 600 samples).
- 2.3.2 medians (1125.2–1129.2 µs) sit just below the twelve-run 2.3.0
  envelope (1131.5–1160.2 µs), suggesting a small (~1–2%) call-overhead
  reduction — suggestive, not conclusive, given the uncontrolled environment
  and single aligned invocation.
- Invocations 4–5 ran with a locally modified `benchmark.py` (the
  `runtime_library` provenance addition, under review in the same change);
  their summaries honestly record `git_dirty: true` at commit `7131a50`.

Host-vs-board comparison stays qualitative: the ~60 µs host ORT figures and
the ~1.14 ms board figures measure different runtimes with different wrapper
semantics on different silicon.

## Environment and uncertainty notes

- The board dropped off the network for ~60 s immediately after the B1 demo
  (uptime continuity rules out a reboot). Most plausible cause in hindsight:
  the desktop image's idle **system suspend**, since disabled by the operator
  (2026-10-20); Wi-Fi power-save was also disabled
  (`iw dev wlan0 set power_save off`, not persistent across reboots).
  Benchmarks ran detached (`nohup`) so connectivity cannot truncate runs.
- `inference_us` includes per-call NCHW→NHWC conversion by the runtime; a
  layout-matched input path would change the number. Documented, not "fixed",
  to keep comparability with the recorded baseline.
- Load averages (≈0.2–0.65 pre-run) show a quiet but not idle system; no
  thermal or frequency pinning was applied. Power, thermal, memory bandwidth,
  and pure NPU execution time remain **NOT measured**.
- Cold-boot repeat completed 2026-10-20 (invocation 3 above). Note the board
  copy's `git_dirty: true` in invocations 1–3 reflects untracked result
  directories under the board tree's older `.gitignore`; the tracked code
  files match release v0.2.0 (`836f429`) exactly.

## Verification

Both invocations' summaries independently recomputed from raw JSONL on the
host (`scripts/recompute_summary.py`): PASS. Raw evidence retained locally in
`results_board*/` and packaged via `make evidence`.
