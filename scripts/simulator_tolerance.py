#!/usr/bin/env python3
"""Simulator-scaled tolerance contract shared by workloads too large (ResNet50,
issue #17) or too foreign (MLPerf Tiny DS-CNN, issue #3) for the NumPy fp16
oracle in reference_oracle.py:
- tolerance scale = rknn-toolkit2's rk3576 simulator, built with the same
  config as convert_rknn.py (fp16 lowering), deviation vs the fp32 reference;
- atol = 4x that deviation rounded up to one significant figure, rtol = 0,
  and atol must stay <= 25% of the peak reference magnitude so it can still
  discriminate wrong outputs (same margins as docs/methodology.md);
- the simulator must agree with the reference on top-1 class (class-score
  outputs only; require_top1=False records it without requiring it).
- optionally, an analytic floor on the scale (KWS Stage 1: the fp16 output
  tensor's own rounding, fp16_output_stage.fp16_rounding_floor): the scale is
  then max(simulator deviation, floor), so a lucky simulator cannot set a
  tolerance tighter than the output format can represent.
The simulator is a scale, not a bound: the board may exceed it, which is a
finding, never a reason to widen the tolerance silently.
"""
import math
from contextlib import contextmanager

import numpy as np

from probe_output import class_agreement

MARGIN = 4.0
MAX_FRACTION_OF_PEAK = 0.25


def choose_atol(deviation, margin=MARGIN):
    """margin x deviation, rounded UP to one significant figure."""
    if not deviation > 0:
        raise ValueError(f'deviation must be positive, got {deviation}')
    v = margin * deviation
    step = 10.0 ** math.floor(math.log10(v))
    return round(math.ceil(round(v / step, 9)) * step, 12)


def justify(sim, ref, floor=None, require_top1=True):
    """require_top1=False is for tensors that are not class scores (the #104
    anchor models): top-1 agreement is still recorded, never required."""
    sim, ref = np.asarray(sim, np.float64).reshape(-1), np.asarray(ref, np.float64).reshape(-1)
    deviation = float(np.max(np.abs(sim - ref)))
    peak = float(np.max(np.abs(ref)))
    scale = deviation if floor is None else max(deviation, floor)
    atol = choose_atol(scale)
    basis = {'simulator_max_abs_deviation': deviation, 'reference_peak_abs': peak,
             'margin': MARGIN, 'atol': atol, 'rtol': 0.0,
             'atol_over_deviation': atol / deviation if deviation > 0 else None,
             'atol_fraction_of_peak': atol / peak,
             'max_fraction_of_peak': MAX_FRACTION_OF_PEAK,
             'simulator_vs_reference': class_agreement(sim, ref)}
    if floor is not None:
        basis.update({'analytic_floor': floor, 'tolerance_scale': scale,
                      'tolerance_scale_source': 'simulator' if deviation >= floor else 'analytic_floor'})
    if atol > MAX_FRACTION_OF_PEAK * peak:
        raise SystemExit(f'FAIL: atol {atol} exceeds {MAX_FRACTION_OF_PEAK:.0%} of peak '
                         f'|reference| {peak}; tolerance could not discriminate wrong outputs')
    if require_top1 and not basis['simulator_vs_reference']['top1_match']:
        raise SystemExit('FAIL: simulator top-1 disagrees with the fp32 reference')
    return basis


@contextmanager
def rk3576_simulator(onnx_path, dataset=None):
    """An rk3576 simulator session built exactly as convert_rknn.py builds:
    unquantized (the compiler still lowers to fp16), or int8-quantized with
    the calibration `dataset` list file. Yields infer(x) -> first output.
    Needs rknn-toolkit2."""
    from rknn.api import RKNN
    r = RKNN(verbose=False)
    try:
        for name, fn in [('config', lambda: r.config(target_platform='rk3576')),
                         ('load_onnx', lambda: r.load_onnx(model=onnx_path)),
                         ('build', lambda: r.build(do_quantization=dataset is not None, dataset=dataset)),
                         ('init_runtime', lambda: r.init_runtime())]:  # no target -> simulator
            ret = fn()
            if ret != 0:
                raise RuntimeError(f'{name} failed: {ret}')
        yield lambda x: r.inference(inputs=[x], data_format=['nchw'])[0]
    finally:
        r.release()


def simulate_rk3576(onnx_path, x):
    """One unquantized rk3576 simulator inference."""
    with rk3576_simulator(onnx_path) as infer:
        return infer(x)
