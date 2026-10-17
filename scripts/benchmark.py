#!/usr/bin/env python3
"""Identical timing/result schema for host ONNX Runtime and board RKNN-Lite2.
Single process, synchronous calls, warmups excluded, no I/O in timed path.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_provenance():
    """Best-effort git commit + dirty state; None fields when git/.git unavailable."""
    import subprocess
    try:
        commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,timeout=10)
        if commit.returncode!=0:
            return {'git_commit':None,'git_dirty':None,
                    'git_note':commit.stderr.strip() or 'git unavailable'}
        status=subprocess.run(['git','status','--porcelain'],capture_output=True,text=True,timeout=10)
        return {'git_commit':commit.stdout.strip(),'git_dirty':bool(status.stdout.strip())}
    except Exception as e:
        return {'git_commit':None,'git_dirty':None,'git_note':str(e)}


class OrtBackend:
    def __init__(self,path):
        import onnxruntime as ort
        self.runtime='onnxruntime'; self.runtime_version=ort.__version__
        o=ort.SessionOptions(); o.intra_op_num_threads=1; o.inter_op_num_threads=1
        o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session=ort.InferenceSession(path,sess_options=o,providers=['CPUExecutionProvider'])
    def infer(self,x):
        return self.session.run(None, {'input':x})[0]
    def close(self): pass


class RknnBackend:
    def __init__(self,path):
        from rknnlite.api import RKNNLite
        self.runtime='rknn-toolkit-lite2'
        try:
            from importlib.metadata import version
            self.runtime_version=version('rknn-toolkit-lite2')
        except Exception:
            self.runtime_version=None
        self.rt=RKNNLite()
        ret=self.rt.load_rknn(path)
        if ret!=0: raise RuntimeError(f'RKNN load_rknn: {ret}')
        ret=self.rt.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
        if ret!=0: raise RuntimeError(f'RKNN init_runtime: {ret}; verify driver/runtime')
    def infer(self,x):
        result=self.rt.inference(inputs=[x], data_format=['nchw'])
        if result is None: raise RuntimeError('RKNN inference returned None')
        return result[0]
    def close(self): self.rt.release()


def percentiles(v):
    a=np.asarray(v,dtype=np.float64)
    return {'median_us':float(np.percentile(a,50)), 'p95_us':float(np.percentile(a,95)),
            'min_us':float(np.min(a)), 'max_us':float(np.max(a)),
            'mean_us':float(np.mean(a)), 'stddev_us':float(np.std(a,ddof=1)) if len(a)>1 else None}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend',required=True, choices=['ort','rknn'])
    p.add_argument('--model')
    p.add_argument('--input',default='artifacts/input.npy')
    p.add_argument('--reference',default='artifacts/reference.npy')
    p.add_argument('--out',default='results')
    p.add_argument('--warmup',type=int,default=30)
    p.add_argument('--iterations',type=int,default=200)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--atol',type=float,default=None)
    p.add_argument('--rtol',type=float,default=None)
    a=p.parse_args()
    if min(a.warmup,a.iterations,a.repeats)<0 or a.iterations==0 or a.repeats==0:
        p.error('iterations/repeats must be positive; warmup must not be negative')
    if a.model is None:
        a.model = 'artifacts/small_cnn.onnx' if a.backend=='ort' else 'artifacts/small_cnn_rk3576.rknn'
    a.atol= a.atol if a.atol is not None else (1e-5 if a.backend=='ort' else .02)
    a.rtol= a.rtol if a.rtol is not None else (1e-5 if a.backend=='ort' else .05)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    x=np.load(a.input,allow_pickle=False).astype(np.float32)
    expected=np.load(a.reference,allow_pickle=False)
    backend=OrtBackend(a.model) if a.backend=='ort' else RknnBackend(a.model)
    rows=[]; reports=[]; correctness=[]
    trace=uuid.uuid4().hex
    try:
        for run in range(a.repeats):
            for _ in range(a.warmup): backend.infer(x)
            batch={'preprocess_us':[],'inference_us':[],'postprocess_us':[],'total_us':[]}
            for i in range(a.iterations):
                span=uuid.uuid4().hex[:16] # outside measured intervals
                t0=time.perf_counter_ns()
                prepared=np.array(x, copy=True, dtype=np.float32, order='C')
                t1=time.perf_counter_ns()
                actual=backend.infer(prepared)
                t2=time.perf_counter_ns()
                flat=np.asarray(actual,dtype=np.float32).reshape(-1)
                top=int(np.argmax(flat))
                t3=time.perf_counter_ns()
                ref=np.asarray(expected,dtype=np.float32).reshape(-1)
                ok=bool(np.allclose(flat,ref,atol=a.atol,rtol=a.rtol))
                worst=float(np.max(np.abs(flat-ref))) if flat.shape==ref.shape else None
                correctness.append(ok)
                durations={'preprocess_us':(t1-t0)/1000,'inference_us':(t2-t1)/1000,
                           'postprocess_us':(t3-t2)/1000,'total_us':(t3-t0)/1000}
                for k,v in durations.items(): batch[k].append(v)
                rows.append({'run':run,'iteration':i,'trace_id':trace,'span_id':span,
                             'backend':a.backend,'correct':ok,'max_abs_error':worst,
                             'argmax':top,**durations})
            reports.append({'run':run,'stages':{k:percentiles(v) for k,v in batch.items()},
                            'all_correct':all(r['correct'] for r in rows if r['run']==run)})
    finally: backend.close()
    medians=[r['stages']['inference_us']['median_us'] for r in reports]
    metadata={'schema_version':'1.1','utc':datetime.now(timezone.utc).isoformat(),
              'backend':a.backend,'runtime':backend.runtime,
              'runtime_version':backend.runtime_version,'numpy_version':np.__version__,
              **git_provenance(),
              'container_image':os.environ.get('CONTAINER_IMAGE'),
              'trace_id':trace,'platform':platform.platform(),
              'machine':platform.machine(),'python':platform.python_version(),
              'model_file':a.model,'model_sha256':sha(a.model),
              'input_sha256':sha(a.input),'reference_sha256':sha(a.reference),
              'warmup':a.warmup,'iterations':a.iterations,'repeats':a.repeats,
              'clock':'time.perf_counter_ns','clock_info':str(time.get_clock_info('perf_counter')),
              'atol':a.atol,'rtol':a.rtol,'all_correct':all(correctness),
              'run_inference_median_us':medians,'run_median_range_us':max(medians)-min(medians),
              'run_reports':reports,
              'coverage':{'host_preprocess_copy':'observed wall time',
                          'runtime_inference_call':'observed wall time, includes binding/scheduling overhead',
                          'postprocess_argmax':'observed wall time',
                          'npu_execution':'NOT independently observed',
                          'memory_bandwidth':'NOT measured',
                          'power':'NOT measured','thermal':'NOT measured'},
              'uncertainty_notes':['No clock calibration or confidence interval claimed',
                                   'Wall-clock measurements include Python/OS jitter',
                                   'Short operations can be dominated by call overhead',
                                   'Each repeat is a separate warmup+measurement batch']}
    (out/f'{a.backend}_samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/f'{a.backend}_summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'backend':a.backend,'run_inference_median_us':medians,
                      'median_range_us':metadata['run_median_range_us'],
                      'correct':all(correctness),
                      'sample_count':len(rows),'summary':str(out/f'{a.backend}_summary.json')},indent=2))
    if not all(correctness): raise SystemExit('FAIL: outputs disagree with reference (see summary and samples)')

if __name__=='__main__': main()
