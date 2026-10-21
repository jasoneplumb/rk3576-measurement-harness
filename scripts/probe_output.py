#!/usr/bin/env python3
"""Untimed output-correctness probe for an RKNN model on the board (issue #17).

Runs a few untimed calls and reports, per call, the validation the
experiment applies (element count, finiteness, tolerance vs reference) plus
top-k class agreement with the reference — the semantic half of the ResNet50
correctness contract that allclose alone does not express. Nothing here is
timed; it is a correctness gate, not a measurement.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import benchmark


def topk(flat, k):
    """Indices of the k largest values, largest first (ties: lower index first)."""
    flat = np.asarray(flat).reshape(-1)
    return [int(i) for i in np.argsort(-flat, kind='stable')[:k]]


def class_agreement(flat, ref, k=5):
    """Top-1 identity and top-k set overlap between an output and the reference."""
    a, r = topk(flat, k), topk(ref, k)
    return {'top1_actual': a[0], 'top1_reference': r[0], 'top1_match': a[0] == r[0],
            f'top{k}_actual': a, f'top{k}_reference': r,
            f'top{k}_overlap': len(set(a) & set(r))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--reference', required=True)
    p.add_argument('--atol', type=float, required=True)
    p.add_argument('--rtol', type=float, required=True)
    p.add_argument('--core-mask', choices=list(benchmark.RknnBackend.CORE_MASKS), default='0')
    p.add_argument('--calls', type=int, default=5)
    p.add_argument('--record-outputs', action='store_true',
                   help='store each call\'s flattened output vector in the report')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    x = np.load(a.input, allow_pickle=False).astype(np.float32)
    ref = np.asarray(np.load(a.reference, allow_pickle=False), dtype=np.float32).reshape(-1)
    backend = benchmark.RknnBackend(a.model, a.core_mask)
    try:
        calls = []
        for _ in range(a.calls):
            flat = np.asarray(backend.infer(x), dtype=np.float32).reshape(-1)
            calls.append({**benchmark.evaluate(flat, ref, a.atol, a.rtol),
                          **(class_agreement(flat, ref) if flat.size == ref.size else {}),
                          **({'output': flat.tolist()} if a.record_outputs else {})})
    finally:
        backend.close()
    report = {'model_sha256': benchmark.sha(a.model), 'input_sha256': benchmark.sha(a.input),
              'reference_sha256': benchmark.sha(a.reference),
              'runtime_library': backend.runtime_library,
              'core_mask_requested': a.core_mask, 'atol': a.atol, 'rtol': a.rtol,
              'reference_peak_abs': float(np.max(np.abs(ref))),
              'calls': calls,
              'all_correct': all(c['correct'] for c in calls),
              'all_top1_match': all(c.get('top1_match', False) for c in calls),
              'timing': 'NOT measured (untimed correctness probe)'}
    Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('all_correct', 'all_top1_match')}
                     | {'max_abs_error': [c['max_abs_error'] for c in calls]}, indent=2))
    if not (report['all_correct'] and report['all_top1_match']):
        raise SystemExit('FAIL: board output violates the correctness contract; see ' + a.out)


if __name__ == '__main__':
    main()
