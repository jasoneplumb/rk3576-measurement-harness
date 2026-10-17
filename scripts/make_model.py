#!/usr/bin/env python3
"""Create an entirely local deterministic Conv/ReLU/Conv/GlobalAveragePool ONNX test model.
No dataset or network downloads are required after pip dependencies are installed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='artifacts')
    a = ap.parse_args()
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261017)
    w1 = (rng.standard_normal((8, 3, 3, 3)) * .05).astype(np.float32)
    b1 = np.zeros((8,), dtype=np.float32)
    w2 = (rng.standard_normal((4, 8, 3, 3)) * .05).astype(np.float32)
    b2 = np.zeros((4,), dtype=np.float32)
    nodes = [
        helper.make_node('Conv', ['input','w1','b1'], ['c1'], pads=[1,1,1,1]),
        helper.make_node('Relu', ['c1'], ['r1']),
        helper.make_node('Conv', ['r1','w2','b2'], ['c2'], pads=[1,1,1,1]),
        helper.make_node('GlobalAveragePool', ['c2'], ['output']),
    ]
    graph = helper.make_graph(nodes, 'small_cnn_v1',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1,3,32,32])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1,4,1,1])],
        [numpy_helper.from_array(x,n) for n,x in [('w1',w1),('b1',b1),('w2',w2),('b2',b2)]])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('',13)], producer_name='rk3576-baseline')
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(d/'small_cnn.onnx'))
    x = rng.uniform(-1,1,(1,3,32,32)).astype(np.float32)
    np.save(d/'input.npy', x)
    opts=ort.SessionOptions(); opts.intra_op_num_threads=1; opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(d/'small_cnn.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    y=sess.run(None, {'input':x})[0]
    assert y.shape == (1,4,1,1)
    np.save(d/'reference.npy', y)
    metadata={'seed':20261017,'model_opset':13,'input_shape':[1,3,32,32],
              'output_shape':[1,4,1,1], 'model_sha256':sha(d/'small_cnn.onnx'),
              'input_sha256':sha(d/'input.npy'),'reference_sha256':sha(d/'reference.npy'),
              'numpy_version':np.__version__,'onnx_version':onnx.__version__,
              'onnxruntime_version':ort.__version__}
    (d/'model_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))

if __name__=='__main__': main()
