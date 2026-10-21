# ROCK 4D / RK3576 measurement harness

[![ci](https://github.com/jasoneplumb/rk3576-measurement-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jasoneplumb/rk3576-measurement-harness/actions/workflows/ci.yml)
![target](https://img.shields.io/badge/target-RK3576%20%2F%20ROCK%204D-blue)
![container](https://img.shields.io/badge/container-ubuntu%2022.04%20amd64-lightgrey)
![python](https://img.shields.io/badge/python-3.10-blue)

Focus: deterministic tiny CNN, synchronous per-call latency and a fully labeled measurement-coverage report. **Not** a hardware performance claim.

Changes per release: [CHANGELOG.md](CHANGELOG.md).

## Quick start

```bash
make all          # validate + build + model + bench + bench-repeat (gates G1-G4)
```

Documentation: [methodology & uncertainty](docs/methodology.md) ·
[host baseline results](docs/results-host-baseline.md) ·
[board-arrival checklist](docs/board-checklist.md) ·
[multicontext: tiny CNN](docs/results-multicontext.md) ·
[multicontext: ResNet50](docs/results-multicontext-resnet50.md) ·
[process-level parallelism](docs/results-process-parallelism.md) ·
[KWS slice design](docs/design-wake-word-slice.md) ·
[KWS baseline](docs/results-kws-baseline.md) ·
[KWS Stage 4b live capture](docs/results-kws-stage4b.md) ·
project conventions and acceptance gates in [CLAUDE.md](CLAUDE.md).

## Host Phase A: run on x86_64 Linux with Docker or Podman

```bash
make build                 # docker build --platform linux/amd64 -t rkbase:latest .
make model                 # generate ONNX model + input + reference + manifest
make bench                 # 30 warmup + 200 iters x 3 runs -> results/
make bench-repeat          # independent repeat -> results_repeat/
```

(The equivalent raw `docker build`/`docker run -v "$PWD":/work -w /work`
commands are in the Makefile.)

Expected files: `artifacts/{small_cnn.onnx,input.npy,reference.npy,model_manifest.json}` and `results/{ort_samples.jsonl,ort_summary.json}`. Inspect `all_correct == true` and 3 inference medians. ORT measurements are CPU-runtime latency **on the host**, not projected RK3576 NPU latency.

## Host Phase A extension: convert to RKNN

```bash
make convert-build         # optional conversion image (large download)
make convert               # ONNX -> small_cnn_rk3576.rknn, prints SHA256
make resnet50              # pinned zoo ResNet50 -> resnet50_rk3576.rknn + input/reference/tolerance (#17)
make kws-build             # TF + tf2onnx export image for the KWS slice (#3)
make kws                   # pinned MLPerf Tiny DS-CNN -> kws_rk3576.rknn + input/reference/tolerance (#3)
make kws-host              # ORT host gate for the KWS model -> results_kws_host/
make rknn-benchmark        # unmodified vendor rknn_benchmark v2.3.2 for the board (arm64 container, #18)
make capture-build         # ea_capture: edge-audio submodule + ES8388 ALSA adapter for the board (arm64 container, #3 Stage 4b)
```

`make capture-build` needs the `edge-audio/` submodule, which is pinned by
SHA: clone with `--recurse-submodules` or run `git submodule update --init`.
Nothing else in the harness needs it.

This downloads extra Rockchip/PyTorch dependencies. If conversion fails: capture complete logs and tool versions; **do not change opset, layout, or quantization and proceed silently.** RKNN conversion is a separate gate. This initial model is intentionally not quantized.

## Target Phase B (after validating Radxa-provided prebuilt YOLOv5 demo)

Use Radxa's RK3576 Debian image initially for NPU vendor-driver compatibility. In a native ARM64 Python environment on the board:

```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip python3-numpy
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install 'rknn-toolkit-lite2==2.3.2'
.venv/bin/python -c 'from rknnlite.api import RKNNLite; print("RKNNLite import OK")'
bash scripts/device_probe.sh board_evidence
.venv/bin/python scripts/benchmark.py --backend rknn
```

If the `pip` package refuses the board's Python ABI, check `python3 --version` against available ARM64 wheels. Do not replace the vendor kernel/driver merely to fix Python packaging.

## Hardware vendor smoke-test first

See https://docs.radxa.com/en/rock4/rock4d/application-dev/npu/npu-test for the official download and executable command. Record stdout, runtime/driver versions, and board image version before trying the custom model. Failure is a driver/firmware/runtime compatibility investigation, **not** benchmark data.

## Acceptance gates

- **A1**: stable model/input hashes and valid ONNX; 3 host runs and raw samples present.
- **A2**: host output matches reference; no warm-up samples in measured data.
- **A3**: complete declared timing boundaries and `NOT measured` coverage fields.
- **A4**: RKNN conversion returns successful build and nonempty file with SHA256.
- **B1**: official Radxa demo succeeds on actual RK3576 (board only).
- **B2**: RKNN-Lite2 loads our model, returns finite output within stated tolerance, 3 runs recorded.
- **B3**: board device/kernel/RKNN provenance captured; repeat-run variation reported.

## Caution

`--backend ort` and `--backend rknn` do not mean equivalent latency semantics: ONNX Runtime CPU call vs RKNN-Lite2 NPU call each include different wrapper and scheduling overhead. `inference_us` is *call wall time*, not pure accelerator time. No claim of cross-device confidence intervals or NPU hardware counters is made.

## Optional sensors

- Seeed reSpeaker XVF3800 USB: on Linux host, first use `lsusb`, `arecord -l`, `arecord --dump-hw-params -D hw:CARD,DEV` (replace with detected ALSA IDs). Audio acquisition can be timed as an independent experiment but **does not feed this vision CNN** without a separately specified feature-transform model.
- P5V04A SUNNY A1503: treat as unverified Raspberry-Pi-v1-family camera. Do not plug into CSI until sensor identity, flex-cable pinout/orientation, electrical compatibility, and RK3576 device-tree driver support are confirmed. A USB UVC camera is the simple acquisition alternative.

## No OpenTelemetry dependency in v0.1

Each sample has a 32-hex `trace_id` and 16-hex `span_id` for future OpenTelemetry mapping. IDs are not currently active spans; they identify samples and are produced outside measured intervals.

## Review limitation

Source files have been statically syntax-checked, but the model/runtime pipeline was not end-to-end executed in the artifact generation environment because ONNX/ONNX Runtime packages were unavailable there. The first host execution is itself acceptance gate A1/A2.
