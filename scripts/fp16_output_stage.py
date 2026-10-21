#!/usr/bin/env python3
"""fp16 output-stage model for the KWS Stage 1 correctness contract (issue #3).

Stage 0 showed that the rk3576 NPU's fp16 softmax floors tiny probabilities at
the fp16 minimum normal (2^-14) and returns the peak one fp16 step below 1.0,
so an absolute tolerance on saturated probabilities is the wrong contract.
Stage 1 replaces it with two contracts, both fixed before the Stage 1 board
run (docs/results-kws-stage1.md):

- Contract L (logits, decisive): the softmax-stripped model's logits against
  the ORT fp32 reference logits. The tolerance scale is the larger of the
  rk3576 simulator deviation and fp16_rounding_floor(): an fp16 output tensor
  cannot be closer to an fp32 reference than half an fp16 ULP per element.
  The softmax is then evaluated host-side, in float64; softmax_relative_bound()
  turns the logit tolerance into a relative bound on every probability.
- Contract P (probabilities, fp16 output model): the original model's fp16
  softmax output may differ from the fp32 reference probability p by at most
  max(2^-14, ulp16(p)) per element: below the minimum normal the output may
  floor to 2^-14 or flush to 0; above it, one ULP allows for an implementation
  that does not round to nearest.

`main()` evaluates untimed board probes (probe_output.py --record-outputs)
against both contracts and documents the fp16 behavior of the output stage.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from benchmark import evaluate, sha
from probe_output import class_agreement

FP16_MANTISSA_BITS = 10
FP16_MIN_NORMAL = 2.0 ** -14
FP16_MIN_SUBNORMAL = 2.0 ** -24
FP16_STEP_BELOW_ONE = 2.0 ** -11   # 1.0 - largest fp16 value below 1.0


def fp16_ulp(x):
    """Spacing of fp16 values in the binade containing |x| (float64, elementwise).
    Below the minimum normal the spacing is the subnormal step 2^-24."""
    a = np.abs(np.asarray(x, np.float64))
    _, e = np.frexp(np.maximum(a, FP16_MIN_NORMAL))  # a = m * 2^e, m in [0.5, 1)
    return np.ldexp(1.0, e - 1 - FP16_MANTISSA_BITS)


def fp16_rounding_floor(ref):
    """Largest error that rounding the reference to fp16 alone can produce:
    max over elements of half an fp16 ULP. An fp16 output tensor cannot be
    held to a tighter absolute tolerance than this."""
    return float(np.max(fp16_ulp(ref)) / 2)


def is_fp16_representable(x):
    """Elementwise: does x survive a float16 round trip exactly?"""
    a = np.asarray(x, np.float64)
    with np.errstate(over='ignore'):
        return a.astype(np.float16).astype(np.float64) == a


def softmax(z):
    """Numerically stable softmax in float64."""
    z = np.asarray(z, np.float64).reshape(-1)
    e = np.exp(z - z.max())
    return e / e.sum()


def softmax_relative_bound(delta):
    """If every logit moves by at most delta, every softmax probability moves
    by at most p * (exp(2 delta) - 1): p'_i / p_i = exp(dz_i) / sum_j p_j exp(dz_j)
    lies in [exp(-2 delta), exp(2 delta)]."""
    if not delta >= 0:
        raise ValueError(f'delta must be non-negative, got {delta}')
    return math.expm1(2.0 * delta)


def fp16_softmax_bound(p):
    """Contract P per-element allowance for an fp16 softmax output against the
    fp32 probability p: max(2^-14, ulp16(p))."""
    return np.maximum(FP16_MIN_NORMAL, fp16_ulp(p))


def check_fp16_softmax(out, p):
    """Contract P on one output vector: finite, element count, every element
    within fp16_softmax_bound(p), and top-1 match."""
    out = np.asarray(out, np.float64).reshape(-1)
    p = np.asarray(p, np.float64).reshape(-1)
    if out.size != p.size or not np.isfinite(out).all():
        return {'correct': False, 'finite': bool(np.isfinite(out).all()),
                'shape_ok': out.size == p.size}
    err, bound = np.abs(out - p), fp16_softmax_bound(p)
    top1 = class_agreement(out, p)['top1_match']
    return {'correct': bool((err <= bound).all() and top1), 'finite': True, 'shape_ok': True,
            'max_abs_error': float(err.max()), 'max_error_over_bound': float((err / bound).max()),
            'top1_match': top1}


def describe_fp16_softmax(out, p):
    """Documents how an fp16 softmax output represents the probabilities p:
    representability, the minimum-normal floor, subnormals, and the peak's
    position in fp16 steps below 1.0."""
    out = np.asarray(out, np.float64).reshape(-1)
    p = np.asarray(p, np.float64).reshape(-1)
    below = p < FP16_MIN_NORMAL
    peak = int(np.argmax(p))
    nearest = p.astype(np.float16).astype(np.float64)
    return {'all_fp16_representable': bool(is_fp16_representable(out).all()),
            'reference_below_min_normal': int(below.sum()),
            'output_at_min_normal': int((out == FP16_MIN_NORMAL).sum()),
            'below_min_normal_output_at_min_normal': int((out[below] == FP16_MIN_NORMAL).sum()),
            'output_zero': int((out == 0).sum()),
            'output_subnormal': int(((out > 0) & (out < FP16_MIN_NORMAL)).sum()),
            'reference_subnormal_representable': int((below & (p >= FP16_MIN_SUBNORMAL)).sum()),
            'output_sum': float(out.sum()),
            'peak_reference': float(p[peak]), 'peak_output': float(out[peak]),
            'peak_round_to_nearest_fp16': float(nearest[peak]),
            'peak_output_steps_below_one': float((1.0 - out[peak]) / FP16_STEP_BELOW_ONE),
            'peak_output_steps_from_nearest': float((nearest[peak] - out[peak]) / fp16_ulp(out[peak]))}


def probe_outputs(report):
    calls = report['calls']
    if not all('output' in c for c in calls):
        raise SystemExit('FAIL: probe report has no recorded outputs; rerun probe_output.py --record-outputs')
    return [np.asarray(c['output'], np.float64) for c in calls]


def analyze(logits_probe, softmax_probe, justification, ref_logits, ref_probs):
    """Both Stage 1 contracts and the fp16 output-stage description from
    untimed board probes. Pure: inputs are already-loaded objects."""
    atol, rtol = justification['atol'], justification['rtol']
    logits = probe_outputs(logits_probe)
    l_calls = [{**evaluate(z, ref_logits, atol, rtol), **class_agreement(z, ref_logits)} for z in logits]
    probs = probe_outputs(softmax_probe)
    rel_bound = softmax_relative_bound(atol)
    host = []
    for z in logits:
        q = softmax(z)
        rel = np.abs(q - ref_probs) / ref_probs
        host.append({'max_abs_error': float(np.max(np.abs(q - ref_probs))),
                     'max_relative_error': float(rel.max()),
                     'within_relative_bound': bool(rel.max() <= rel_bound),
                     **class_agreement(q, ref_probs)})
    model = softmax(logits[0])
    p_calls = [check_fp16_softmax(o, ref_probs) for o in probs]
    return {
        'contract_L_logits': {
            'atol': atol, 'rtol': rtol, 'calls': l_calls,
            'all_correct': all(c['correct'] and c['top1_match'] for c in l_calls),
            'calls_identical': all(np.array_equal(z, logits[0]) for z in logits),
            'all_fp16_representable': all(bool(is_fp16_representable(z).all()) for z in logits),
            'reference_elements_above_atol': int((np.abs(ref_logits) > atol).sum())},
        'host_softmax_of_board_logits': {
            'relative_bound': rel_bound, 'calls': host,
            'all_within_relative_bound': all(h['within_relative_bound'] for h in host)},
        'contract_P_fp16_softmax': {
            'calls': p_calls, 'all_correct': all(c['correct'] for c in p_calls),
            'calls_identical': all(np.array_equal(o, probs[0]) for o in probs)},
        'fp16_output_stage_vs_reference': describe_fp16_softmax(probs[0], ref_probs),
        'fp16_output_stage_vs_host_softmax_of_board_logits': describe_fp16_softmax(probs[0], model),
        'provenance': {k: {'model_sha256': r['model_sha256'], 'reference_sha256': r['reference_sha256'],
                           'input_sha256': r['input_sha256'], 'runtime_library': r['runtime_library']}
                       for k, r in (('logits_probe', logits_probe), ('softmax_probe', softmax_probe))},
        'timing': 'NOT measured (untimed probes)'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--logits-probe', required=True)
    p.add_argument('--softmax-probe', required=True)
    p.add_argument('--justification', default='artifacts/kws_logits_tolerance_justification.json')
    p.add_argument('--reference-logits', default='artifacts/kws_reference_logits.npy')
    p.add_argument('--reference', default='artifacts/kws_reference.npy')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    logits_probe = json.loads(Path(a.logits_probe).read_text())
    softmax_probe = json.loads(Path(a.softmax_probe).read_text())
    for report, ref in ((logits_probe, a.reference_logits), (softmax_probe, a.reference)):
        if report['reference_sha256'] != sha(ref):
            raise SystemExit(f'FAIL: probe reference_sha256 does not match {ref}')
    result = analyze(logits_probe, softmax_probe, json.loads(Path(a.justification).read_text()),
                     np.load(a.reference_logits, allow_pickle=False).astype(np.float64).reshape(-1),
                     np.load(a.reference, allow_pickle=False).astype(np.float64).reshape(-1))
    Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k]['all_correct'] for k in ('contract_L_logits', 'contract_P_fp16_softmax')}
                     | {'host_softmax_within_bound':
                        result['host_softmax_of_board_logits']['all_within_relative_bound']}, indent=2))


if __name__ == '__main__':
    main()
