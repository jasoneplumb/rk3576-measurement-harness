#!/usr/bin/env python3
"""MLPerf Tiny keyword-spotting workload (issue #3, first slice): the DS-CNN
reference model as a deterministic, non-streaming inference through the
existing ONNX -> ORT reference -> RKNN pathway. Not the board; two stages in
two containers (TensorFlow/tf2onnx and rknn-toolkit2 do not share a protobuf pin):

  --stage export     rkbase-kws (TensorFlow + tf2onnx, Dockerfile.kws)
      SHA256-checks the pinned upstream files, dequantizes the reference
      submission's int8 MFCC sample into the stored float input, runs the
      floating-point SavedModel in TensorFlow (an implementation independent
      of ONNX Runtime), and converts that SavedModel to ONNX.
  --stage reference  rkbase-convert (onnxruntime + rknn-toolkit2)
      ORT-CPU fp32 reference on the stored input; ORT must agree with the
      TensorFlow output within the ORT tolerance (conversion fidelity); the
      rk3576 simulator sets the rknn tolerance scale (simulator_tolerance.py).

Why the SavedModel, not upstream's kws_ref_model_float32.tflite: despite its
name that file stores the five standard-conv weights as int8 (dynamic-range
quantization), and TFLite's hybrid kernels also quantize activations at run
time, so it does not compute the fp32 function. See
docs/design-wake-word-slice.md and docs/results-kws-baseline.md.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmark import ORT_DEFAULT_ATOL, ORT_DEFAULT_RTOL, sha
from probe_output import class_agreement

# mlcommons/tiny tag v1.1. The trained models are unchanged since bceb91c
# (2021-12-13); kws_ref_model.tflite also matches upstream's own .md5 file.
MLPERF_TINY_TAG = 'v1.1'
MLPERF_TINY_COMMIT = '360bf095d4620057cbda8c73a507b2a61341c669'
TRAINED = 'training/keyword_spotting/trained_models'
SOURCES = {  # artifacts/kws_src/<name>: (upstream path under benchmark/, SHA256)
    'kws_ref_model/saved_model.pb': (
        f'{TRAINED}/kws_ref_model/saved_model.pb',
        '80665dd19eeb03d1152fdc098b5635261731b23478d09f6ff2166da799f98138'),
    'kws_ref_model/variables/variables.data-00000-of-00001': (
        f'{TRAINED}/kws_ref_model/variables/variables.data-00000-of-00001',
        '5ebfddd34e85a2d35e87e27a8a803353534019bb460907b16db5fa72d757e8c5'),
    'kws_ref_model/variables/variables.index': (
        f'{TRAINED}/kws_ref_model/variables/variables.index',
        '3f21dd9ea6736e20e70c5ed2f40ed9d8a7d12b98316ac0e4ab8f4eb7e303d738'),
    # int8 model: source of the sample's quantization params and an upstream
    # top-1 cross-check; it is not the reference.
    'kws_ref_model.tflite': (
        f'{TRAINED}/kws_ref_model.tflite',
        'aeea436800704fce17b17292e4412630ad856e9d777c044c64ef748a880bd0ae'),
    'kws_input_data.cc': (
        'reference_submissions/keyword_spotting/kws/kws_input_data.cc',
        '86677d920aaeef0f48c472305d3fe0bad7466d69780f0978fa40fc7cbb06f676'),
}
# Class order of get_dataset.word_labels / kws_model_settings.cc kCategoryLabels.
LABELS = ('down', 'go', 'left', 'no', 'off', 'on', 'right', 'stop', 'up', 'yes',
          'silence', 'unknown')
FRAMES, COEFFS = 49, 10   # 49 MFCC frames (30 ms window, 20 ms stride) x 10 coefficients
ONNX_OPSET = 13
GENERATED_COUNTER = re.compile(r'__\d+')
SIGNATURE, INPUT_NAME, OUTPUT_NAME = 'serving_default', 'input_1', 'dense'
SRC = Path('artifacts/kws_src')
SAVED_MODEL = SRC / 'kws_ref_model'
ONNX = Path('artifacts/kws_ref_model.onnx')
INPUT = Path('artifacts/kws_input.npy')
TF_OUT = Path('artifacts/kws_tf_output.npy')
EXPORT_MANIFEST = Path('artifacts/kws_export.json')
REFERENCE = Path('artifacts/kws_reference.npy')
JUSTIFICATION = Path('artifacts/kws_tolerance_justification.json')


def source_url(name):
    return (f'https://raw.githubusercontent.com/mlcommons/tiny/{MLPERF_TINY_COMMIT}/'
            f'benchmark/{SOURCES[name][0]}')


def parse_int8_sample(text, size=FRAMES * COEFFS):
    """The single g_kws_inputs row of the reference submission's
    kws_input_data.cc as an int8 vector. Refuses anything but exactly one row
    of `size` values in int8 range."""
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)
    m = re.search(r'g_kws_inputs\s*\[[^\]]*\]\s*\[[^\]]*\]\s*=\s*\{(.*)\}\s*;', text, flags=re.S)
    if not m:
        raise ValueError('g_kws_inputs initializer not found')
    rows = re.findall(r'\{([^{}]*)\}', m.group(1))
    if len(rows) != 1:
        raise ValueError(f'expected exactly one input row, found {len(rows)}')
    values = [int(v) for v in re.findall(r'-?\d+', rows[0])]
    if len(values) != size:
        raise ValueError(f'expected {size} values, found {len(values)}')
    if not all(-128 <= v <= 127 for v in values):
        raise ValueError('value outside int8 range')
    return np.array(values, dtype=np.int8)


def dequantize(q, scale, zero_point):
    """TFLite affine dequantization real = scale * (q - zero_point), in float32."""
    if not scale > 0:
        raise ValueError(f'scale must be positive, got {scale}')
    return np.float32(scale) * (np.asarray(q, np.int32) - int(zero_point)).astype(np.float32)


def nhwc_to_nchw(x):
    """(1, 49, 10, 1) TFLite layout -> contiguous (1, 1, 49, 10) for the ONNX graph,
    which tf2onnx exports with --inputs-as-nchw."""
    x = np.asarray(x, np.float32)
    if x.shape != (1, FRAMES, COEFFS, 1):
        raise ValueError(f'expected (1, {FRAMES}, {COEFFS}, 1), got {x.shape}')
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def label_of(flat):
    return LABELS[int(np.argmax(np.asarray(flat).reshape(-1)))]


def canonical_names(model):
    """tf2onnx numbers generated names (`const_fold_opt__66`) from a counter
    that varies run to run even with PYTHONHASHSEED fixed, so identical graphs
    serialize differently. Renumber every such name in graph order and sort
    initializers by name; values and topology are untouched."""
    g = model.graph
    mapping = {}

    def canon(name):
        if GENERATED_COUNTER.search(name) and name not in mapping:
            mapping[name] = GENERATED_COUNTER.sub(f'__k{len(mapping)}', name)
        return mapping.get(name, name)

    for v in list(g.input) + list(g.output) + list(g.value_info):
        v.name = canon(v.name)
    for node in g.node:
        node.name = canon(node.name)
        node.input[:] = [canon(n) for n in node.input]
        node.output[:] = [canon(n) for n in node.output]
    for init in g.initializer:
        init.name = canon(init.name)
    inits = sorted((type(t).FromString(t.SerializeToString()) for t in g.initializer),
                   key=lambda t: t.name)
    del g.initializer[:]
    g.initializer.extend(inits)
    return model


def cross_check(ort_out, tf_out, atol=ORT_DEFAULT_ATOL, rtol=ORT_DEFAULT_RTOL):
    """ONNX conversion fidelity: two independent fp32 implementations (ORT on
    the converted ONNX, TensorFlow on the source SavedModel) must agree within
    the tolerance the ORT host gate enforces, and on top-1."""
    o = np.asarray(ort_out, np.float64).reshape(-1)
    t = np.asarray(tf_out, np.float64).reshape(-1)
    if o.size != t.size:
        raise SystemExit(f'FAIL: ORT output has {o.size} elements, TensorFlow {t.size}')
    deviation = float(np.max(np.abs(o - t)))
    agreement = class_agreement(o, t)
    if not np.allclose(o, t, atol=atol, rtol=rtol):
        raise SystemExit(f'FAIL: ORT vs TensorFlow deviation {deviation} exceeds atol={atol}/rtol={rtol}')
    if not agreement['top1_match']:
        raise SystemExit('FAIL: ORT top-1 disagrees with TensorFlow')
    return {'ort_vs_tensorflow_max_abs_deviation': deviation, 'ort_atol': atol, 'ort_rtol': rtol,
            'ort_vs_tensorflow': agreement}


def check_sources():
    for name, (_, want) in SOURCES.items():
        got = sha(SRC / name)
        if got != want:
            raise SystemExit(f'FAIL: {SRC / name} SHA256 {got} != pinned {want}')


def export():
    check_sources()
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')  # before import: no oneDNN op reordering
    import tensorflow as tf

    q8 = parse_int8_sample((SRC / 'kws_input_data.cc').read_text()).reshape(1, FRAMES, COEFFS, 1)
    # reference kernels, no XNNPACK delegate
    i8 = tf.lite.Interpreter(model_path=str(SRC / 'kws_ref_model.tflite'),
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    i8.allocate_tensors()
    in8, out8 = i8.get_input_details()[0], i8.get_output_details()[0]
    scale, zero_point = in8['quantization']
    i8.set_tensor(in8['index'], q8)
    i8.invoke()
    int8_out = i8.get_tensor(out8['index']).copy()

    x_nhwc = dequantize(q8, scale, zero_point)
    fn = tf.saved_model.load(str(SAVED_MODEL)).signatures[SIGNATURE]
    tf_out = fn(**{INPUT_NAME: tf.constant(x_nhwc)})[OUTPUT_NAME].numpy().astype(np.float32)
    if label_of(tf_out) != label_of(int8_out):
        raise SystemExit(f'FAIL: fp32 SavedModel top-1 {label_of(tf_out)!r} disagrees with the '
                         f'upstream int8 model {label_of(int8_out)!r} on its own sample')
    np.save(INPUT, nhwc_to_nchw(x_nhwc))
    np.save(TF_OUT, tf_out)

    # static batch of 1 (RKNN needs fixed shapes); NCHW input so the stored
    # tensor and benchmark.RknnBackend's data_format='nchw' mean the same thing
    subprocess.run([sys.executable, '-m', 'tf2onnx.convert', '--saved-model', str(SAVED_MODEL),
                    '--signature_def', SIGNATURE, '--opset', str(ONNX_OPSET),
                    '--inputs', f'{INPUT_NAME}:0[1,{FRAMES},{COEFFS},1]',
                    '--inputs-as-nchw', f'{INPUT_NAME}:0', '--output', str(ONNX)], check=True)
    import onnx
    model = canonical_names(onnx.load(str(ONNX)))
    onnx.checker.check_model(model)
    onnx.save(model, str(ONNX))

    from importlib.metadata import version
    manifest = {'source': {'repository': 'mlcommons/tiny', 'tag': MLPERF_TINY_TAG,
                           'commit': MLPERF_TINY_COMMIT,
                           'files': {n: {'url': source_url(n), 'sha256': h}
                                     for n, (_, h) in SOURCES.items()}},
                'input': {'origin': 'reference submission g_kws_inputs[0] (int8 MFCC), '
                                    'dequantized with kws_ref_model.tflite input params',
                          'int8_scale': float(scale), 'int8_zero_point': int(zero_point),
                          'layout': f'NCHW (1, 1, {FRAMES}, {COEFFS})', 'sha256': sha(INPUT)},
                'int8_model_on_int8_sample': {'output': int8_out.reshape(-1).tolist(),
                                              'top1_label': label_of(int8_out)},
                'tensorflow_savedmodel_fp32': {'output_sha256': sha(TF_OUT),
                                               'output_sum': float(tf_out.sum()),
                                               'top1_label': label_of(tf_out)},
                'onnx': {'path': str(ONNX), 'sha256': sha(ONNX), 'opset': ONNX_OPSET,
                         'converter': f"tf2onnx {version('tf2onnx')}",
                         'inputs_as_nchw': [f'{INPUT_NAME}:0'],
                         'names': 'canonical_names() applied'},
                'tensorflow_version': tf.__version__, 'numpy_version': np.__version__,
                'onnx_version': version('onnx'),
                'tf_enable_onednn_opts': os.environ['TF_ENABLE_ONEDNN_OPTS']}
    EXPORT_MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: manifest[k] for k in ('int8_model_on_int8_sample',
                                               'tensorflow_savedmodel_fp32', 'onnx')}, indent=2))


def reference():
    import onnxruntime as ort
    from benchmark import OrtBackend
    from simulator_tolerance import justify, simulate_rk3576

    check_sources()
    manifest = json.loads(EXPORT_MANIFEST.read_text())
    for path, want in ((ONNX, manifest['onnx']['sha256']), (INPUT, manifest['input']['sha256']),
                       (TF_OUT, manifest['tensorflow_savedmodel_fp32']['output_sha256'])):
        if sha(path) != want:
            raise SystemExit(f'FAIL: {path} does not match {EXPORT_MANIFEST}; rerun --stage export')
    x = np.load(INPUT, allow_pickle=False)
    ref = np.asarray(OrtBackend(str(ONNX)).infer(x), np.float32)
    np.save(REFERENCE, ref)
    fidelity = cross_check(ref, np.load(TF_OUT, allow_pickle=False))
    sim = simulate_rk3576(str(ONNX), x)

    from importlib.metadata import version
    basis = {'contract': 'ORT-CPU fp32 reference, cross-checked against the TensorFlow '
                         'SavedModel (ort_atol/ort_rtol); rk3576 simulator deviation sets the '
                         'rknn tolerance scale (not a bound); finite, element count, top-1',
             'source': manifest['source'], 'input': manifest['input'],
             'onnx_sha256': sha(ONNX), 'input_sha256': sha(INPUT),
             'reference_sha256': sha(REFERENCE),
             'input_shape': list(x.shape), 'reference_shape': list(ref.shape),
             'reference_top1_label': label_of(ref), 'labels': list(LABELS),
             'onnxruntime_version': ort.__version__, 'numpy_version': np.__version__,
             'rknn_toolkit2_version': version('rknn-toolkit2'),
             **fidelity, **justify(sim, ref)}
    JUSTIFICATION.write_text(json.dumps(basis, indent=2) + '\n')
    print(json.dumps({k: basis[k] for k in ('reference_top1_label', 'ort_vs_tensorflow_max_abs_deviation',
                                            'simulator_max_abs_deviation', 'reference_peak_abs',
                                            'atol', 'rtol', 'simulator_vs_reference')}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=['export', 'reference'])
    {'export': export, 'reference': reference}[p.parse_args().stage]()


if __name__ == '__main__':
    main()
