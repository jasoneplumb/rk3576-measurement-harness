#!/usr/bin/env python3
"""MobileNetV2 workload (issue #38): stored input, ORT fp32 reference, and an
empirical tolerance justification. RUN IN rkbase-convert (needs cv2,
onnxruntime, rknn-toolkit2), not on the board.

Third point on the classification size curve after the tiny CNN and ResNet50,
so it reuses ResNet50's correctness contract: ORT CPU fp32 as the reference and
the rk3576 simulator's deviation as the tolerance scale
(`simulator_tolerance.py`), not the NumPy oracle, whose naive conv loops do not
scale.

Model: the zoo's `mobilenetv2-12.onnx` (opset 12, input `input` [1,3,224,224],
output `output` [1,1000]). The graph ends in `Gemm`, so the output is **logits,
not probabilities** -- no softmax is applied here or on the board.

Preprocessing, and where it deliberately differs from the zoo's demo
(`examples/mobilenet/python/mobilenet.py` at ZOO_COMMIT):

- **Resize:** `bell.jpg` is 500x333, resized straight to 224x224 with
  `cv2.resize`'s default INTER_LINEAR, exactly as the demo does. No
  aspect-preserving resize-and-crop; the distortion is part of the fixed input.
- **Colour order: RGB, where the demo uses BGR.** The demo feeds
  `cv2.imread`'s BGR array to the NPU while configuring ImageNet mean/std,
  which are defined for RGB -- so its channels 0 and 2 are swapped relative to
  the statistics applied to them. We convert to RGB so the normalization
  matches its own constants, as `prepare_resnet50.py` does.
- **Mean/std: the zoo's ImageNet constants, applied HOST-side** rather than
  folded into the RKNN graph via `rknn.config(mean_values=..., std_values=...)`
  as the demo does. The stored `.npy` is then the exact tensor both ORT and the
  board consume, so the host-vs-board comparison is on an identical input
  rather than on uint8 NHWC one side and float NCHW the other.
- **Layout:** contiguous float32 NCHW, batch 1.

These choices match ResNet50's, which is the point: the two workloads differ in
model size, not in preprocessing discipline.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import ORT_DEFAULT_ATOL, ORT_DEFAULT_RTOL, OrtBackend, sha
# The ImageNet normalization is shared with ResNet50 on purpose: same mean/std,
# same host-side application, so the size curve varies only the model.
from prepare_resnet50 import MEAN, STD, normalize
from simulator_tolerance import justify, simulate_rk3576

# rknn_model_zoo examples/mobilenet at this commit (its download_model.sh link
# for the ONNX; bell.jpg and synset.txt from the same tree).
ZOO_COMMIT = '837db8e992815ff8647eadb709f07067f4bc3a71'
ONNX_SHA256 = '10c7eccc10d48a50265ed7904e00673690d56d1653a8e1e90a4b2b69e5add47a'
IMAGE_SHA256 = '6153a0531ca7daf03edc3bfc0b771c2c5cb424ba6c537e9ff154534c7db0b8b8'
INPUT_HW = (224, 224)


def preprocess(bgr):
    """Zoo-demo geometry (direct INTER_LINEAR resize to 224x224) with the
    colour order corrected to RGB, then the shared ImageNet normalization."""
    import cv2
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise SystemExit(f'FAIL: expected a colour image, got {None if bgr is None else bgr.shape}')
    # cv2.resize takes (width, height); the target is square, so the order is moot.
    resized = cv2.resize(bgr, (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_LINEAR)
    return normalize(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', default='artifacts/mobilenetv2-12.onnx')
    p.add_argument('--image', default='artifacts/bell.jpg')
    p.add_argument('--input-out', default='artifacts/mobilenetv2_input.npy')
    p.add_argument('--reference-out', default='artifacts/mobilenetv2_reference.npy')
    p.add_argument('--justification-out',
                   default='artifacts/mobilenetv2_tolerance_justification.json')
    a = p.parse_args()
    for path, want in ((a.onnx, ONNX_SHA256), (a.image, IMAGE_SHA256)):
        if sha(path) != want:
            raise SystemExit(f'FAIL: {path} SHA256 {sha(path)} != pinned {want}')

    import cv2
    import onnxruntime as ort

    x = preprocess(cv2.imread(a.image, cv2.IMREAD_COLOR))
    np.save(a.input_out, x)

    ref = np.asarray(OrtBackend(a.onnx).infer(x), np.float32)
    np.save(a.reference_out, ref)

    sim = simulate_rk3576(a.onnx, x)

    from importlib.metadata import version
    basis = {'contract': 'ORT-CPU fp32 reference; rk3576 simulator deviation sets the '
                         'tolerance scale (not a bound); finite, element count, top-1',
             'source': {'rknn_model_zoo_commit': ZOO_COMMIT, 'onnx_sha256': ONNX_SHA256,
                        'image': 'examples/mobilenet/model/bell.jpg',
                        'image_sha256': IMAGE_SHA256},
             'preprocessing': {'resize': 'cv2.resize to 224x224, INTER_LINEAR, no crop',
                               'colour_order': 'RGB (the zoo demo feeds BGR)',
                               'normalization': 'ImageNet mean/std host-side, not folded '
                                                'into the RKNN graph',
                               'mean': [float(v) for v in MEAN],
                               'std': [float(v) for v in STD],
                               'layout': 'NCHW float32, batch 1'},
             'output_semantics': 'logits (graph ends in Gemm; no softmax)',
             # The rknn path's atol/rtol come from justify(): the simulator's
             # deviation under fp16 lowering. The ort path compares ORT against
             # a reference ORT itself produced on this same stored input, so it
             # tests reproducibility, not numerics -- no empirical scale exists
             # to derive (a zero deviation is not a tolerance). The harness
             # defaults are declared as that reproducibility guard, which also
             # keeps `make mobilenetv2-host` from recording a stale basis.
             'ort_atol': ORT_DEFAULT_ATOL, 'ort_rtol': ORT_DEFAULT_RTOL,
             'ort_tolerance_rationale': 'host gate re-runs ORT against its own stored '
                                        'reference; the harness ORT defaults act as a '
                                        'reproducibility guard, not a derived bound',
             'input_sha256': sha(a.input_out), 'reference_sha256': sha(a.reference_out),
             'input_shape': list(x.shape), 'reference_shape': list(ref.shape),
             'onnxruntime_version': ort.__version__, 'numpy_version': np.__version__,
             'rknn_toolkit2_version': version('rknn-toolkit2'),
             **justify(sim, ref)}
    Path(a.justification_out).write_text(json.dumps(basis, indent=2) + '\n')
    print(json.dumps({k: basis[k] for k in ('simulator_max_abs_deviation', 'reference_peak_abs',
                                            'atol', 'rtol', 'simulator_vs_reference')}, indent=2))


if __name__ == '__main__':
    main()
