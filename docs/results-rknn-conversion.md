# RKNN conversion result (gate G7) — 2026-10-17

`small_cnn.onnx` converted to an RK3576 RKNN artifact on the x86-64 host.
**Conversion success is not evidence of NPU execution** — that claim waits for
gate B2 on the physical board.

## Provenance

- Toolkit: rknn-toolkit2 **2.3.2** (librknnc 2.3.2, e045de294f@2025-04-07),
  installed in `rkbase-convert:latest` (Ubuntu 22.04, linux/amd64; see
  `Dockerfile.rknn` — note `libgl1`/`libglib2.0-0` are required because the
  toolkit imports cv2)
- Source ONNX SHA256: `2ee3714861b96bf86fa9979a6670275af989b7a66ab64f70215c0b8e0e2511fe`
- Output `artifacts/small_cnn_rk3576.rknn` (58,544 bytes), SHA256:
  `327a5216c9e09db092aec96dd0e8b13ad8964de0ffba29651a8a218cfe7489d3`
- `target_platform=rk3576`, `do_quantization=False`
- Full log retained locally at `conversion_logs/convert_rknn.log` (not committed)

## Notable compiler behavior

- Tensors were lowered to **FLOAT16** on the NPU path even with quantization
  disabled (two warnings: `qtype ... set to float16 by default`). Expect
  reduced precision vs. the fp32 reference — board-side default tolerances
  are justified empirically in `artifacts/tolerance_justification.json`
  (see `docs/methodology.md`, "FP16 tolerance basis").
- `GlobalAveragePool` was decomposed into additional Conv ops by the compiler;
  the deployed graph is not op-for-op identical to the ONNX graph.
- Memory footprint reported by the compiler: 70 KB internal, 22 KB weights.

## Status

G7 ✅ — successful build, nonempty artifact with recorded SHA256. NPU
execution remains **NOT observed** until gates B1–B2 (`docs/board-checklist.md`).
