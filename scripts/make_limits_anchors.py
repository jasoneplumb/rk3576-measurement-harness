#!/usr/bin/env python3
"""Anchor models for issue #104 (per-call limits): four deterministic ONNX
graphs, each built so that one per-call limit is EXPECTED to dominate. The
expected class is a hypothesis that the manipulation checks M1-M4
(docs/preregistration-limits.md) test; it is never assumed.

  sync     one Add on 8 elements                 near-empty: fixed per-call cost
  compute  8 x (3x3 Conv 256->256 + Relu) @ 14x14  arithmetic (but ~1.2 MB fp16 weights/layer)
  memory   12 x (1x1 Conv 16->16 + Relu) @ 256x256, then GlobalAveragePool
                                                 low arithmetic intensity, large activations
  datamove one per-channel Add on a 1x8x512x512 tensor, in and out
                                                 large host<->NPU tensors, one cheap op

For each anchor: ONNX (seeded weights), a seeded float32 input, the ORT fp32
reference (benchmark.OrtBackend, single-threaded), a simulator-scaled tolerance
(simulator_tolerance.justify, with the fp16 output-rounding floor; top-1 is
recorded, not required: these outputs are not class scores) and the rk3576 RKNN
(convert_rknn.convert, the same fp16 build every workload uses). RUN IN
rkbase-convert (`make limits-anchors`); nothing here touches the board.

Artifacts (gitignored, never committed): artifacts/limits_<name>.onnx,
limits_<name>_input.npy, limits_<name>_reference.npy,
limits_<name>_tolerance_justification.json, limits_<name>_rk3576.rknn and
artifacts/limits_anchors_manifest.json (every SHA256). ONNX, input and
reference are deterministic; the RKNN export is not byte-reproducible (#17),
so the manifest's RKNN SHA256 identifies the file a session runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEED = 104
OPSET = 13


def _conv(name, x, out, pads):
    from onnx import helper
    return helper.make_node('Conv', [x, f'{name}_w', f'{name}_b'], [out], pads=pads)


def build(name, rng):
    """(nodes, initializers, input shape, output shape, input array) for one anchor."""
    from onnx import helper
    nodes, inits = [], {}
    if name == 'sync':
        shape = out_shape = [1, 8, 1, 1]
        inits['bias'] = rng.uniform(-1, 1, shape).astype(np.float32)
        nodes.append(helper.make_node('Add', ['input', 'bias'], ['output']))
        x = rng.uniform(-1, 1, shape).astype(np.float32)
    elif name == 'compute':
        shape = out_shape = [1, 256, 14, 14]
        prev = 'input'
        for i in range(8):
            inits[f'c{i}_w'] = (rng.standard_normal((256, 256, 3, 3)) * np.sqrt(2 / (9 * 256))).astype(np.float32)
            inits[f'c{i}_b'] = np.zeros(256, np.float32)
            nodes.append(_conv(f'c{i}', prev, f'c{i}', [1, 1, 1, 1]))
            out = 'output' if i == 7 else f'r{i}'
            nodes.append(helper.make_node('Relu', [f'c{i}'], [out]))
            prev = out
        x = rng.standard_normal(shape).astype(np.float32)
    elif name == 'memory':
        shape, out_shape = [1, 16, 256, 256], [1, 16, 1, 1]
        prev = 'input'
        for i in range(12):   # Relu between convs: consecutive linear 1x1 convs could otherwise be folded
            inits[f'c{i}_w'] = (rng.standard_normal((16, 16, 1, 1)) * np.sqrt(2 / 16)).astype(np.float32)
            inits[f'c{i}_b'] = np.zeros(16, np.float32)
            nodes.append(_conv(f'c{i}', prev, f'c{i}', [0, 0, 0, 0]))
            nodes.append(helper.make_node('Relu', [f'c{i}'], [f'r{i}']))
            prev = f'r{i}'
        nodes.append(helper.make_node('GlobalAveragePool', [prev], ['output']))
        x = rng.uniform(-1, 1, shape).astype(np.float32)
    elif name == 'datamove':
        shape = out_shape = [1, 8, 512, 512]
        inits['bias'] = rng.uniform(-1, 1, (1, 8, 1, 1)).astype(np.float32)
        nodes.append(helper.make_node('Add', ['input', 'bias'], ['output']))
        x = rng.uniform(-1, 1, shape).astype(np.float32)
    else:
        raise ValueError(name)
    return nodes, inits, shape, out_shape, x


ANCHORS = ('sync', 'compute', 'memory', 'datamove')


def make_onnx(name, path, rng):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes, inits, shape, out_shape, x = build(name, rng)
    graph = helper.make_graph(nodes, f'limits_{name}_v1',
                              [helper.make_tensor_value_info('input', TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info('output', TensorProto.FLOAT, out_shape)],
                              [numpy_helper.from_array(v, k) for k, v in inits.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', OPSET)], producer_name='rk3576-limits')
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='artifacts')
    p.add_argument('--only', nargs='*', choices=ANCHORS, default=list(ANCHORS))
    p.add_argument('--no-rknn', action='store_true', help='ONNX, input, reference and tolerance only')
    a = p.parse_args()

    from benchmark import OrtBackend, sha
    from fp16_output_stage import fp16_rounding_floor
    from simulator_tolerance import justify, simulate_rk3576

    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    manifest_path = d / 'limits_anchors_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in ANCHORS:   # fixed order and one generator per anchor: --only never shifts another anchor's draws
        rng = np.random.default_rng([SEED, ANCHORS.index(name)])
        if name not in a.only:
            continue
        base = d / f'limits_{name}'
        onnx_path, inp, ref_path = Path(f'{base}.onnx'), Path(f'{base}_input.npy'), Path(f'{base}_reference.npy')
        x = make_onnx(name, onnx_path, rng)
        np.save(inp, x)
        ref = np.asarray(OrtBackend(str(onnx_path)).infer(x), np.float32)
        np.save(ref_path, ref)
        entry = {'onnx': str(onnx_path), 'onnx_sha256': sha(onnx_path), 'input': str(inp), 'input_sha256': sha(inp),
                 'reference': str(ref_path), 'reference_sha256': sha(ref_path),
                 'input_shape': list(x.shape), 'output_shape': list(ref.shape), 'seed': [SEED, ANCHORS.index(name)]}
        if not a.no_rknn:
            from importlib.metadata import version

            from convert_rknn import convert
            sim = simulate_rk3576(str(onnx_path), x)
            basis = {'contract': 'ORT-CPU fp32 reference; rk3576 simulator deviation (floored at the fp16 output '
                                 'rounding) sets the tolerance scale, not a bound; finite, element count. Top-1 is '
                                 'recorded, not required (not class scores)',
                     'input_sha256': entry['input_sha256'], 'reference_sha256': entry['reference_sha256'],
                     'rknn_toolkit2_version': version('rknn-toolkit2'),
                     **justify(sim, ref, floor=fp16_rounding_floor(ref), require_top1=False)}
            just = Path(f'{base}_tolerance_justification.json')
            just.write_text(json.dumps(basis, indent=2) + '\n')
            rknn = Path(f'{base}_rk3576.rknn')
            conv = convert(str(onnx_path), str(rknn))
            entry.update({'tolerance_justification': str(just), 'tolerance_justification_sha256': sha(just),
                          'atol': basis['atol'], 'rtol': basis['rtol'],
                          'rknn': str(rknn), 'rknn_sha256': conv['sha256']})
        manifest[name] = entry
    from importlib.metadata import version
    manifest['_versions'] = {'numpy': np.__version__, 'onnx': version('onnx'), 'onnxruntime': version('onnxruntime')}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: {f: v.get(f) for f in ('onnx_sha256', 'rknn_sha256', 'atol', 'rtol')}
                      for k, v in manifest.items() if not k.startswith('_')}, indent=2))


if __name__ == '__main__':
    main()
