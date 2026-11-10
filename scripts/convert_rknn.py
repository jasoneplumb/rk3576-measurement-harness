#!/usr/bin/env python3
"""RUN ON x86_64/ARM64 HOST with rknn-toolkit2, not on the board."""
import argparse
import hashlib
import json
from pathlib import Path


def convert(model, output, dataset=None):
    """ONNX -> RKNN for rk3576: unquantized (the compiler still lowers to fp16),
    or int8-quantized with the calibration `dataset` list file. Returns the
    record printed by main(). Needs rknn-toolkit2."""
    from rknn.api import RKNN
    r=RKNN(verbose=True)
    try:
        for name,fn in [('config',lambda:r.config(target_platform='rk3576')),
                        ('load_onnx',lambda:r.load_onnx(model=model)),
                        ('build',lambda:r.build(do_quantization=dataset is not None,dataset=dataset)),
                        ('export_rknn',lambda:r.export_rknn(output))]:
            ret=fn()
            if ret != 0: raise RuntimeError(f'{name} failed: {ret}')
    finally:
        r.release()
    digest=hashlib.sha256(Path(output).read_bytes()).hexdigest()
    return {'rknn_file':output,'sha256':digest,'quantized':dataset is not None,
            'dataset':dataset,'target':'rk3576'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='artifacts/small_cnn.onnx')
    p.add_argument('--output',default='artifacts/small_cnn_rk3576.rknn')
    p.add_argument('--dataset',default=None,
                   help='calibration list file; quantizes to int8 (default: unquantized)')
    a=p.parse_args()
    print(json.dumps(convert(a.model,a.output,a.dataset),indent=2))

if __name__=='__main__': main()
