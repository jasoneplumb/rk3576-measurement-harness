# ROCK 4D / RK3576 measurement harness

[![ci](https://github.com/jasoneplumb/rk3576-measurement-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jasoneplumb/rk3576-measurement-harness/actions/workflows/ci.yml)
![target](https://img.shields.io/badge/target-RK3576%20%2F%20ROCK%204D-blue)
![container](https://img.shields.io/badge/container-ubuntu%2022.04%20amd64-lightgrey)
![python](https://img.shields.io/badge/python-3.10-blue)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Focus: a fully labeled measurement-coverage report with explicit uncertainty, and synchronous per-call latency. **Not** a hardware performance claim. Scope covered so far: a deterministic tiny CNN baseline, NPU multi-context and process-level concurrency characterization, and the keyword-spotting (KWS) streaming vertical slice (Stages 0–6: model → corpus accuracy → on-board MFCC → streaming → live microphone → whole-device energy at boundary 3 → duty cycling: power-state residency and latency).

Changes per release: [CHANGELOG.md](CHANGELOG.md).

## Quick start

```bash
make all          # validate + build + model + oracle + test + bench + bench-repeat + verify (gates G1-G4)
```

Documentation: [methodology & uncertainty](docs/methodology.md) ·
[host baseline results](docs/results-host-baseline.md) ·
[board-arrival checklist](docs/board-checklist.md) ·
[board baseline (B1–B3)](docs/results-board-baseline.md) ·
[RKNN conversion](docs/results-rknn-conversion.md) ·
[multicontext: tiny CNN](docs/results-multicontext.md) ·
[multicontext: ResNet50](docs/results-multicontext-resnet50.md) ·
[ResNet50 bimodality pre-registration](docs/preregistration-resnet50-bimodality.md) ·
[ResNet50 bimodality](docs/results-resnet50-bimodality.md) ·
[ResNet50 DDR level pre-registration](docs/preregistration-resnet50-ddr.md) ·
[ResNet50 DDR level](docs/results-resnet50-ddr.md) ·
[MobileNetV2 pre-registration](docs/preregistration-mobilenetv2.md) ·
[MobileNetV2 fp16 vs int8](docs/results-mobilenetv2.md) ·
[STREAM co-run pre-registration](docs/preregistration-stream-corun.md) ·
[STREAM co-run](docs/results-stream-corun.md) ·
[process-level parallelism](docs/results-process-parallelism.md) ·
[multicontext `--processes` pre-registration](docs/preregistration-multicontext-processes.md) ·
[placement-attribution pre-registration](docs/preregistration-multicontext-placement.md) ·
[unpinned multicontext placement](docs/results-multicontext-placement.md) ·
[engine interface design](docs/design-engine-interface.md) ·
[schema promotion pre-registration](docs/preregistration-schema-promotion.md) ·
[second backend & schema promotion](docs/results-schema-promotion.md) ·
[non-blocking promotion pre-registration](docs/preregistration-nonblocking-promotion.md) ·
[non-blocking promotion: schema frozen](docs/results-nonblocking-promotion.md) ·
[KWS slice design](docs/design-wake-word-slice.md) ·
[workload research suite](docs/design-workload-suite.md) ·
[KWS baseline](docs/results-kws-baseline.md) ·
[KWS Stage 1 logits contract](docs/results-kws-stage1.md) ·
[KWS Stage 2 corpus accuracy](docs/results-kws-stage2.md) ·
[KWS Stage 3 on-board MFCC](docs/results-kws-stage3.md) ·
[KWS Stage 4 streaming](docs/results-kws-stage4.md) ·
[KWS Stage 4b live capture](docs/results-kws-stage4b.md) ·
[KWS Stage 5 pre-registration](docs/preregistration-kws-stage5.md) ·
[KWS Stage 5 energy](docs/results-kws-stage5.md) ·
[KWS Stage 6 pre-registration](docs/preregistration-kws-stage6.md) ·
[KWS Stage 6 duty cycling](docs/results-kws-stage6.md) ·
[FNB58 energy pre-registration](docs/preregistration-fnb58-energy.md) ·
[FNB58 automated whole-device energy](docs/results-fnb58-energy.md) ·
[Stage 6 duty-cycled energy pre-registration](docs/preregistration-kws-stage6-energy.md) ·
[Stage 6 duty-cycled energy](docs/results-kws-stage6-energy.md) ·
[KWS Stage 8 OpenTelemetry export](docs/results-kws-stage8-otel.md) ·
[session drift pre-registration](docs/preregistration-drift.md) ·
[session drift at the block timescale](docs/results-drift.md) ·
[A72 governor-pin pre-registration](docs/preregistration-governor-pin.md) ·
[A72 governor pin: wander not removed](docs/results-governor-pin.md) ·
[power-path pre-registration](docs/preregistration-power-path.md) ·
[power path: no state tracks the wander](docs/results-power-path.md) ·
[RKNNLite async_mode: a no-op](docs/results-rknn-async-mode.md) ·
project conventions and acceptance gates in [CLAUDE.md](CLAUDE.md).

## Host Phase A: run on x86_64 Linux with Docker or Podman

```bash
make build                 # docker build --platform linux/amd64 -t rkbase:latest .
make model                 # generate ONNX model + input + reference + manifest
make bench                 # 30 warmup + 200 iters x 3 runs -> results/
make bench-repeat          # independent repeat -> results_repeat/
make validate              # offline static checks (no numpy/onnx required)
make test                  # unit tests in-container (boundaries, output validation, recompute)
make oracle                # independent NumPy forward pass + FP16 tolerance justification
make verify                # recompute summary stats from raw samples (stdlib-only, runs on host)
make evidence              # verify, then package a checksummed raw-evidence bundle -> evidence/
make clean                 # remove generated artifacts, results*, and conversion logs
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
make kws-logits            # Stage 1 (after make kws): softmax-stripped DS-CNN, logits reference + tolerance, RKNN
make kws-logits-host       # Stage 1 host gate: ORT logits vs stored reference logits -> results_kws_logits_host/
make rknn-benchmark        # unmodified vendor rknn_benchmark v2.3.2 for the board (arm64 container, #18)
make stream-build          # unmodified STREAM 5.10 (OpenMP) for the board (arm64 container, #20)
make capture-build         # ea_capture: edge-audio submodule + ES8388 ALSA adapter for the board (arm64 container, #3 Stage 4b)
```

`make capture-build` needs the `edge-audio/` submodule, which is pinned by
SHA: clone with `--recurse-submodules` or run `git submodule update --init`.
Nothing else in the harness needs it.

### KWS corpus, pipeline, and streaming targets (issue #3, Stages 2–4b)

Each stage's board runs are pulled back before its `-analyze` target;
see the matching `docs/results-kws-stage*.md` for the procedure.

```bash
# Stage 2: fixed kws01 corpus
make kws-corpus            # TFDS-pinned Speech Commands v2 -> kws01 features + int8 calibration set
make kws-i8                # int8 RKNN of the logits model, train-split calibration
make kws-corpus-host       # ORT fp32 over the corpus -> per-clip references
make kws-corpus-contract   # simulator per-clip contract -> artifacts/kws_stage2_contract.json
make kws-corpus-analyze    # statistics from pulled board runs -> results_kws_stage2_analysis.json

# Stage 3: on-board MFCC as a timed stage
make kws-stage3-clips      # kws01 WAVs + clip list from the test archive only
make kws-stage3-tolerance  # subset bundle + contract F tolerance (TF fp32 vs fp64)
make kws-stage3-contract   # contracts F/L -> artifacts/kws_stage3_contract.json
make kws-stage3-host       # NumPy MFCC + ORT over the subset, invocation + repeat
make kws-stage3-analyze    # contracts F and L, latency split -> results_kws_stage3_analysis.json

# Stage 4: deterministic-playback streaming
make kws-stage4-streams    # pinned development + evaluation streams
make kws-stage4-dev        # ORT fp32 over the development stream
make kws-stage4-tune       # detection-parameter grid -> docs/kws_stage4/frozen_parameters.json
make kws-stage4-host       # ORT fp32 over the evaluation stream with frozen parameters, invocation + repeat
make kws-stage4-analyze    # ledger, misses, false activations, latency -> results_kws_stage4_analysis.json

# Stage 4b: live microphone acquisition
make kws-stage4b-analyze   # integrity, clock mapping, latency, vs Stage 4 -> results_kws_stage4b_analysis.json
```

This downloads extra Rockchip/PyTorch dependencies. If conversion fails: capture complete logs and tool versions; **do not change opset, layout, or quantization and proceed silently.** RKNN conversion is a separate gate. This initial model is intentionally not quantized.

## Target Phase B: board bring-up (completed)

The board is live: a Radxa ROCK 4D (silkscreen hardware revision 1.12, advertised as 1.1) arrived 2026-10-20, and gates B1–B3 passed; see [board baseline](docs/results-board-baseline.md). The steps below are kept as the reference for reproducing that bring-up.

Radxa's RK3576 Debian image was used for NPU vendor-driver compatibility. In a native ARM64 Python environment on the board:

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

## Consolidated board baseline (issue #107)

One session reports latency, throughput, whole-device power, energy per
inference, accuracy and software versions for MobileNetV2 fp16 and int8:
`docs/results-rock4d-baseline.md`, with the machine-readable summary in
`docs/baseline/rock4d-baseline-summary.json`. The executable configuration is
`configs/baseline-rock4d.json`; the protocol is fixed in
`docs/preregistration-rock4d-baseline.md`.

```bash
make baseline-session   # bench host: board at the same commit, FNB58 capture running
make baseline-analyze   # pinned container -> results_board_baseline/summary.json
```

Latency there is synchronous call wall time and power is boundary 3
(whole-device at the DC input). Neither is an NPU-only figure.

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
- Radxa Camera 4K (Sony IMX415, 8 MP, M12 × 0.5 lens mount; stock lens 88.2° diagonal / 75° horizontal field of view): the recommended wide-angle camera. It uses the board's 4-lane 31-pin 0.3 mm CSI connector and the `rock-4d-radxa-camera-4k` overlay (`rsetup` → Overlays → Manage overlays, then reboot). Of the five ROCK 4D camera overlays on the board image, it is the only one with an ISP tuning file (`/etc/iqfiles/imx415_RADXA-CAMERA-4K_DEFAULT.json`); Radxa lists weaker colour for the 8M 219 and 13M 214. For a wider view, fit a 1/2.8-inch M12 lens and record which one: the tuning file's lens-shading data assumes the stock lens. Not yet tested on this board. A USB UVC camera is the simple acquisition alternative.

## No OpenTelemetry dependency

Each sample has a 32-hex `trace_id` and 16-hex `span_id` for future OpenTelemetry mapping. IDs are not active spans and no OpenTelemetry export is performed; they identify samples and are produced outside measured intervals. Export is roadmap Stage 8 in [the KWS slice design](docs/design-wake-word-slice.md).

## License

Apache License 2.0. See [LICENSE](LICENSE). The `edge-audio` submodule carries its own license (also Apache-2.0).
