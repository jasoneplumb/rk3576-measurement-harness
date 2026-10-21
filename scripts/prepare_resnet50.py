#!/usr/bin/env python3
"""ResNet50 saturation workload (issue #17): stored input, fp32 reference,
and an empirical tolerance justification. RUN IN rkbase-convert (needs cv2,
onnxruntime, rknn-toolkit2), not on the board.

Why not the NumPy oracle: reference_oracle.py's naive conv loops do not scale
to ResNet50 (53 convs at 224x224), so the correctness contract is defined
differently and documented in docs/results-multicontext-resnet50.md:
- reference = benchmark.OrtBackend (ORT CPU, single-threaded, fp32) on the
  stored input;
- tolerance scale = rknn-toolkit2's rk3576 simulator, built with the same
  config as convert_rknn.py (fp16 lowering), deviation vs the reference;
- atol = 4x that deviation rounded up to one significant figure, rtol = 0,
  and atol must stay <= 25% of the peak reference magnitude so it can still
  discriminate wrong outputs (same margins as docs/methodology.md);
- the simulator must agree with the reference on top-1 class.
The simulator is a scale, not a bound: the board may exceed it, which is a
finding, never a reason to widen the tolerance silently.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from benchmark import OrtBackend, sha
from probe_output import class_agreement

# rknn_model_zoo examples/resnet (commit below): ONNX via its download_model.sh
# link, which differs byte-wise from onnx/models@8e893eb (re-serialized with a
# static batch of 1); the zoo's file is the pre-validated rk3576 source.
ZOO_COMMIT = '837db8e992815ff8647eadb709f07067f4bc3a71'
ONNX_SHA256 = '868b9232278efd4da8f10b9a99070eeaa983cd32ffbb2883b111219114242bb1'
IMAGE_SHA256 = 'c350299c6283d5f62fecf1f845b6b3be9aafec8dff528ca09a129990f0a584b0'
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
MARGIN = 4.0
MAX_FRACTION_OF_PEAK = 0.25


def normalize(rgb_hwc_u8):
    """ImageNet normalization (the zoo's mean/std, applied host-side instead of
    folded into the RKNN graph) -> contiguous float32 NCHW batch of 1."""
    x = (np.asarray(rgb_hwc_u8, np.float32) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def choose_atol(deviation, margin=MARGIN):
    """margin x deviation, rounded UP to one significant figure."""
    if not deviation > 0:
        raise ValueError(f'deviation must be positive, got {deviation}')
    v = margin * deviation
    step = 10.0 ** math.floor(math.log10(v))
    return round(math.ceil(round(v / step, 9)) * step, 12)


def justify(sim, ref):
    sim, ref = np.asarray(sim, np.float64).reshape(-1), np.asarray(ref, np.float64).reshape(-1)
    deviation = float(np.max(np.abs(sim - ref)))
    peak = float(np.max(np.abs(ref)))
    atol = choose_atol(deviation)
    basis = {'simulator_max_abs_deviation': deviation, 'reference_peak_abs': peak,
             'margin': MARGIN, 'atol': atol, 'rtol': 0.0,
             'atol_over_deviation': atol / deviation, 'atol_fraction_of_peak': atol / peak,
             'max_fraction_of_peak': MAX_FRACTION_OF_PEAK,
             'simulator_vs_reference': class_agreement(sim, ref)}
    if atol > MAX_FRACTION_OF_PEAK * peak:
        raise SystemExit(f'FAIL: atol {atol} exceeds {MAX_FRACTION_OF_PEAK:.0%} of peak '
                         f'|reference| {peak}; tolerance could not discriminate wrong outputs')
    if not basis['simulator_vs_reference']['top1_match']:
        raise SystemExit('FAIL: simulator top-1 disagrees with the fp32 reference')
    return basis


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', default='artifacts/resnet50-v2-7.onnx')
    p.add_argument('--image', default='artifacts/dog_224x224.jpg')
    p.add_argument('--input-out', default='artifacts/resnet50_input.npy')
    p.add_argument('--reference-out', default='artifacts/resnet50_reference.npy')
    p.add_argument('--justification-out', default='artifacts/resnet50_tolerance_justification.json')
    a = p.parse_args()
    for path, want in ((a.onnx, ONNX_SHA256), (a.image, IMAGE_SHA256)):
        if sha(path) != want:
            raise SystemExit(f'FAIL: {path} SHA256 {sha(path)} != pinned {want}')

    import cv2
    import onnxruntime as ort
    from rknn.api import RKNN

    bgr = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (224, 224, 3):
        raise SystemExit(f'FAIL: expected a 224x224 colour image, got {None if bgr is None else bgr.shape}')
    x = normalize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    np.save(a.input_out, x)

    ref = np.asarray(OrtBackend(a.onnx).infer(x), np.float32)
    np.save(a.reference_out, ref)

    r = RKNN(verbose=False)
    try:
        for name, fn in [('config', lambda: r.config(target_platform='rk3576')),
                         ('load_onnx', lambda: r.load_onnx(model=a.onnx)),
                         ('build', lambda: r.build(do_quantization=False)),
                         ('init_runtime', lambda: r.init_runtime())]:  # no target -> simulator
            ret = fn()
            if ret != 0:
                raise RuntimeError(f'{name} failed: {ret}')
        sim = r.inference(inputs=[x], data_format=['nchw'])[0]
    finally:
        r.release()

    from importlib.metadata import version
    basis = {'contract': 'ORT-CPU fp32 reference; rk3576 simulator deviation sets the '
                         'tolerance scale (not a bound); finite, element count, top-1',
             'source': {'rknn_model_zoo_commit': ZOO_COMMIT, 'onnx_sha256': ONNX_SHA256,
                        'image': 'examples/resnet/model/dog_224x224.jpg',
                        'image_sha256': IMAGE_SHA256},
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
