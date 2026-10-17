#!/usr/bin/env python3
"""Independent correctness oracle: recompute the CNN forward pass directly in
NumPy from the weights stored in the ONNX file — no ONNX Runtime involved.

Two checks:
1. FP32 oracle: the hand-rolled forward pass must match the stored reference
   (produced by ONNX Runtime) within --fp32-tol. Two independent
   implementations agreeing is the correctness oracle.
2. FP16 emulation: inputs, weights, and inter-op activations rounded to
   float16, accumulation in float32. This puts an empirical SCALE on the
   deviation the RK3576's FP16 NPU path may introduce (the conversion lowered
   tensors to float16). It approximates rounding behavior; it is NOT a bound
   on NPU error — the NPU's accumulation order and internals differ.

Writes artifacts/tolerance_justification.json and fails if the default RKNN
atol does not exceed the emulated FP16 deviation by --min-margin.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

# The justification must describe the tolerance the harness actually uses.
from benchmark import RKNN_DEFAULT_ATOL, RKNN_DEFAULT_RTOL

MAX_ATOL_FRACTION_OF_OUTPUT = 0.25  # above this, the tolerance stops discriminating


def conv2d_3x3_pad1(x, w, b):
    """x (C,H,W), w (O,C,3,3), pads=[1,1,1,1], stride 1; float32 accumulation."""
    C, H, W = x.shape
    O = w.shape[0]
    xp = np.zeros((C, H + 2, W + 2), dtype=np.float32)
    xp[:, 1:-1, 1:-1] = x
    out = np.empty((O, H, W), dtype=np.float32)
    for o in range(O):
        acc = np.zeros((H, W), dtype=np.float32)
        for c in range(C):
            for i in range(3):
                for j in range(3):
                    acc += np.float32(w[o, c, i, j]) * xp[c, i:i + H, j:j + W]
        out[o] = acc + np.float32(b[o])
    return out


def forward(x, weights, fp16=False):
    """Conv/ReLU/Conv/GlobalAveragePool. fp16=True rounds inputs, weights, and
    every inter-op activation to float16 (compute still float32)."""
    def q(a):
        a = np.asarray(a, dtype=np.float32)
        return a.astype(np.float16).astype(np.float32) if fp16 else a
    w1, b1, w2, b2 = (q(weights[k]) for k in ('w1', 'b1', 'w2', 'b2'))
    h = q(conv2d_3x3_pad1(q(x[0]), w1, b1))
    h = q(np.maximum(h, 0))
    h = q(conv2d_3x3_pad1(h, w2, b2))
    y = h.mean(axis=(1, 2), dtype=np.float32).reshape(1, -1, 1, 1)
    return q(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='artifacts/small_cnn.onnx')
    p.add_argument('--input', default='artifacts/input.npy')
    p.add_argument('--reference', default='artifacts/reference.npy')
    p.add_argument('--out', default='artifacts/tolerance_justification.json')
    p.add_argument('--fp32-tol', type=float, default=1e-5)
    p.add_argument('--min-margin', type=float, default=4.0,
                   help='required ratio of rknn atol to emulated fp16 deviation')
    a = p.parse_args()

    model = onnx.load(a.model)
    weights = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    missing = {'w1', 'b1', 'w2', 'b2'} - set(weights)
    if missing:
        raise SystemExit(f'FAIL: initializers missing from ONNX graph: {sorted(missing)}')
    x = np.load(a.input, allow_pickle=False).astype(np.float32)
    ref = np.load(a.reference, allow_pickle=False).astype(np.float32)

    y32 = forward(x, weights, fp16=False)
    if y32.shape != ref.shape:
        raise SystemExit(f'FAIL: oracle shape {y32.shape} != reference shape {ref.shape}')
    fp32_dev = float(np.max(np.abs(y32 - ref)))

    y16 = forward(x, weights, fp16=True)
    fp16_dev = float(np.max(np.abs(y16 - y32)))

    report = {
        'fp32_oracle_max_abs_dev': fp32_dev,
        'fp32_tol': a.fp32_tol,
        'fp16_emulation_max_abs_dev': fp16_dev,
        'reference_abs_max': float(np.max(np.abs(ref))),
        'rknn_default_atol': RKNN_DEFAULT_ATOL,
        'rknn_default_rtol': RKNN_DEFAULT_RTOL,
        'atol_over_fp16_dev': (RKNN_DEFAULT_ATOL / fp16_dev) if fp16_dev > 0 else None,
        'atol_fraction_of_max_output': RKNN_DEFAULT_ATOL / float(np.max(np.abs(ref))),
        'min_margin_required': a.min_margin,
        'max_atol_fraction_of_output': MAX_ATOL_FRACTION_OF_OUTPUT,
        'note': ('fp16 emulation rounds inputs/weights/inter-op activations to '
                 'float16 with float32 accumulation; it scales expected NPU fp16 '
                 'deviation but is not a bound on it'),
    }
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

    if fp32_dev > a.fp32_tol:
        raise SystemExit(f'FAIL: fp32 oracle deviates from reference by {fp32_dev} '
                         f'(> {a.fp32_tol}); independent implementations disagree')
    if fp16_dev > 0 and RKNN_DEFAULT_ATOL < a.min_margin * fp16_dev:
        raise SystemExit(f'FAIL: rknn atol {RKNN_DEFAULT_ATOL} is below '
                         f'{a.min_margin}x emulated fp16 deviation ({fp16_dev}); '
                         'tolerance not justified')
    if report['atol_fraction_of_max_output'] > MAX_ATOL_FRACTION_OF_OUTPUT:
        raise SystemExit(f'FAIL: rknn atol {RKNN_DEFAULT_ATOL} is '
                         f"{report['atol_fraction_of_max_output']:.0%} of the peak output "
                         'magnitude; a tolerance that large cannot discriminate wrong outputs')
    print('PASS: fp32 oracle matches reference; rknn atol exceeds '
          f'{a.min_margin}x emulated fp16 deviation and stays below '
          f'{MAX_ATOL_FRACTION_OF_OUTPUT:.0%} of peak output magnitude')


if __name__ == '__main__':
    main()
