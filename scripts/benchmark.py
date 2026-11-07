#!/usr/bin/env python3
"""Identical timing/result schema for host ONNX Runtime and board RKNN-Lite2.
Single process, synchronous calls, warmups excluded, no I/O in timed path.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from engine import UNKNOWN, capability, outputs_from, single_output

SCHEMA_VERSION = '1.5'  # 1.5 adds memory_footprint; 1.4 adds p90_us/p99_us per stage and percentile_basis; 1.3 adds cpus_requested/allowed, cpufreq_pre/post, optional per-call placement
STAGES = ('preprocess_us', 'inference_us', 'postprocess_us', 'total_us')
# Single source of truth for default tolerances; reference_oracle.py imports
# these so the justification can never describe a tolerance the harness
# is not actually using.
ORT_DEFAULT_ATOL = ORT_DEFAULT_RTOL = 1e-5
RKNN_DEFAULT_ATOL = 2e-3
RKNN_DEFAULT_RTOL = 0.05


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mapped_runtime_library():
    """The librknnrt this process actually mapped, hashed; None if not mapped.
    The pip package version does not identify it (RKNNLite hard-loads
    /usr/lib/librknnrt.so), so the mapping is the record."""
    try:
        for line in Path('/proc/self/maps').read_text().splitlines():
            if 'librknnrt' in line:
                p=line.split()[-1]
                return {'path':p,'sha256':sha(p)}
    except Exception:
        pass
    return None


def git_provenance():
    """Best-effort git commit + dirty state; None fields when git/.git unavailable."""
    import subprocess
    try:
        commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,timeout=10)
        if commit.returncode!=0:
            return {'git_commit':None,'git_dirty':None,
                    'git_note':commit.stderr.strip() or 'git unavailable'}
        # untracked non-ignored files count as dirty: an un-added source file can
        # change behavior; venvs/result dirs are kept clean via .gitignore instead
        status=subprocess.run(['git','status','--porcelain'],capture_output=True,text=True,timeout=10)
        return {'git_commit':commit.stdout.strip(),'git_dirty':bool(status.stdout.strip())}
    except Exception as e:
        return {'git_commit':None,'git_dirty':None,'git_note':str(e)}


def resolved_packages():
    """Every installed distribution, pinned as name==version (the resolved set,
    not just the requirements input)."""
    try:
        from importlib.metadata import distributions
        return sorted({f"{d.metadata['Name']}=={d.version}"
                       for d in distributions() if d.metadata['Name']})
    except Exception as e:
        return [f'unavailable: {e}']


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def host_provenance():
    """Static host/board identity. Collected once, entirely outside timed regions.
    Fields are best-effort: /proc paths exist on Linux (container or board), not macOS."""
    info={'cpu_count':os.cpu_count(),'kernel':platform.release()}
    cpuinfo=read_text('/proc/cpuinfo')
    if cpuinfo:
        for line in cpuinfo.splitlines():
            if line.lower().startswith(('model name','hardware','cpu part')):
                info['cpu_model']=line.split(':',1)[1].strip(); break
    meminfo=read_text('/proc/meminfo')
    if meminfo:
        try:
            info['mem_total_kb']=int(meminfo.split('MemTotal:')[1].split('kB')[0].strip())
        except Exception:
            pass
    dt=read_text('/proc/device-tree/model')  # present on the RK3576 board, absent on x86
    if dt:
        info['device_tree_model']=dt.replace('\x00',' ').strip()
    return info


def loadavg():
    try: return list(os.getloadavg())
    except Exception: return None


def parse_cpu_list(text):
    """Kernel cpu-list format ('0-3,6') -> sorted list of cpu ids."""
    cpus = set()
    for part in text.strip().split(','):
        if not part:
            continue
        lo, _, hi = part.partition('-')
        lo, hi = int(lo), int(hi or lo)
        if hi < lo:
            raise ValueError(f'bad cpu range {part!r}')
        cpus.update(range(lo, hi + 1))
    return sorted(cpus)


def cpufreq_snapshot():
    """Governor and current frequency of every cpufreq policy (Linux sysfs,
    readable without root); empty where absent (macOS, most containers)."""
    base = Path('/sys/devices/system/cpu/cpufreq')
    return {p.name: {'cpus': read_text(p / 'related_cpus'), 'governor': read_text(p / 'scaling_governor'),
                     'cur_khz': read_text(p / 'scaling_cur_freq')}
            for p in sorted(base.glob('policy*'))} if base.exists() else {}


def cpus_allowed():
    for line in (read_text('/proc/self/status') or '').splitlines():
        if line.startswith('Cpus_allowed_list:'):
            return parse_cpu_list(line.split(':', 1)[1])
    return None


def pin(a):
    """Applies a.cpus (kernel cpu-list; None leaves affinity alone) to this
    process before any runtime or child starts, then verifies it against
    /proc/self/status Cpus_allowed_list. Returns (requested, allowed)."""
    requested = None
    if a.cpus:
        requested = parse_cpu_list(a.cpus)
        os.sched_setaffinity(0, requested)
    allowed = cpus_allowed()
    if requested is not None and allowed != requested:
        raise SystemExit(f'FAIL: process may run on cpus {allowed}, requested {requested}')
    return requested, allowed


def stat_processor(text):
    """Field 39 ('processor': the CPU the task last ran on) of a
    /proc/<pid>/stat line. comm (field 2) may hold spaces or ')', so fields
    are counted after its last ')'; field 3 is index 0 there."""
    return int(text.rsplit(')', 1)[1].split()[36])


def read_int(path):
    """An integer sysfs/procfs attribute, or None when absent or unreadable."""
    text=read_text(path) if path is not None else None
    try: return int(text) if text is not None else None
    except ValueError: return None


class Placement:
    """Per-call placement probe (#24), called OUTSIDE the timed region. Each
    call returns {'cpu': the CPU the calling thread is on (/proc/thread-self/
    stat field 39), 'cpu_khz': that CPU's cpufreq policy scaling_cur_freq,
    'ddr_hz' / 'npu_hz': the DDR controller's and the NPU's devfreq cur_freq}.
    No governor is controlled; this records them, never sets them. A value is
    None where procfs/sysfs is absent (macOS, most containers)."""
    DEVFREQ=(('ddr_hz','dmc'),('npu_hz','*.npu'))
    def __init__(self, cpufreq_root='/sys/devices/system/cpu/cpufreq', stat='/proc/thread-self/stat',
                 devfreq_root='/sys/class/devfreq'):
        self.stat=Path(stat)
        self.freq={int(c):p/'scaling_cur_freq' for p in sorted(Path(cpufreq_root).glob('policy*'))
                   for c in (read_text(p/'related_cpus') or '').split()}
        self.devfreq={key:next((d/'cur_freq' for d in sorted(Path(devfreq_root).glob(pattern))),None)
                      for key,pattern in self.DEVFREQ}
    def __call__(self):
        try: cpu=stat_processor(self.stat.read_text())
        except (OSError,IndexError,ValueError): cpu=None
        return {'cpu':cpu,'cpu_khz':read_int(self.freq.get(cpu)),
                **{key:read_int(path) for key,path in self.devfreq.items()}}


ORT_NONBLOCKING_INTRA_OP_THREADS=2   # RunAsync refuses an intra-op pool with no thread beyond the caller


class AsyncRequest:
    """One non-blocking request in flight (#48). The runtime's completion callback
    stamps t_complete_ns first, in the engine namespace, then publishes the outputs
    or the error and sets done. Nothing here is a device event."""
    def __init__(self):
        self.done=threading.Event(); self.t_complete_ns=None; self.outputs=None; self.error=None
    def _complete(self,outputs,user_data,err):
        self.t_complete_ns=time.perf_counter_ns()      # completion observed: first thing in the callback
        self.error=err or None; self.outputs=outputs; self.done.set()


class OrtBackend:
    def __init__(self,path,profile_prefix=None,nonblocking=False):
        """profile_prefix (optional): enable ORT's profiler, which timestamps every
        session.run in its own clock (us since this session's profiling start).
        nonblocking (#48): enable submit() via session.run_async. ORT 1.19.2 refuses
        RunAsync with intra_op_num_threads=1, so a non-blocking context runs with
        ORT_NONBLOCKING_INTRA_OP_THREADS, recorded as a negotiated capability."""
        import onnxruntime as ort
        self.runtime='onnxruntime'; self.runtime_version=ort.__version__
        self.nonblocking=bool(nonblocking)
        self.intra_op_threads=ORT_NONBLOCKING_INTRA_OP_THREADS if self.nonblocking else 1
        o=ort.SessionOptions(); o.intra_op_num_threads=self.intra_op_threads; o.inter_op_num_threads=1
        o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if profile_prefix:
            o.enable_profiling=True; o.profile_file_prefix=str(profile_prefix)
        self.profiling=bool(profile_prefix)
        self.session=ort.InferenceSession(path,sess_options=o,providers=['CPUExecutionProvider'])
        self.input_name=self.session.get_inputs()[0].name  # 'input' (small CNN), 'data' (ResNet50)
        self.output_names=[o.name for o in self.session.get_outputs()]
    def infer(self,x):
        """The output of a single-output model (raises for several: never outputs[0] silently)."""
        return single_output(self.session.run(None, {self.input_name:x}))
    def infer_all(self,x):
        """Every output, in the session's order, with name and shape (engine.OutputTensor)."""
        return outputs_from(self.session.run(None, {self.input_name:x}), self.output_names)
    def submit(self,x):
        """Non-blocking submission (#48): hands one request to session.run_async and
        returns its AsyncRequest at once; completion arrives on an ORT pool thread."""
        if not self.nonblocking:
            raise RuntimeError('submit() needs OrtBackend(nonblocking=True)')
        req=AsyncRequest()
        self.session.run_async(None,{self.input_name:x},req._complete,None)
        return req
    def capabilities(self,core_mask=None,timestamps=False):
        """Negotiation record (engine.capability): an NPU core mask is rejected (the CPU EP
        has none); intra-op threads are 1 (2 when non-blocking: RunAsync needs a pool thread);
        submission is session.run or run_async; backend timestamps come from ORT's profiler
        when enabled."""
        return [capability('core_mask',core_mask,None,'not applicable to the ORT CPU EP'),
                capability('intra_op_threads',self.intra_op_threads,self.intra_op_threads,
                           'RunAsync requires an intra-op pool thread beyond the caller (ORT 1.19.2)'
                           if self.nonblocking else None),
                capability('submission','nonblocking' if self.nonblocking else 'blocking',
                           'run_async' if self.nonblocking else 'session.run'),
                capability('backend_timestamps',True if timestamps else None,
                           'ort_profiler' if self.profiling else None)]
    def profile_events(self):
        """Ends profiling; returns (profile file, [(ts_us, dur_us)] of every session.run in
        call order, in this session's profiler clock)."""
        path=self.session.end_profiling()
        events=json.loads(Path(path).read_text())
        return path,[(e['ts'],e['dur']) for e in events if e.get('cat')=='Session' and e.get('name')=='model_run']
    def close(self): pass


class RknnBackend:
    # RK3576 has two NPU cores (G0-verified 2026-10-20). The runtime silently
    # substitutes unsupported masks (e.g. NPU_CORE_2 -> NPU_CORE_0) with only a
    # log warning and ret=0, and exposes no API to query the accepted mask —
    # so we record the REQUESTED mask and never claim an accepted one.
    CORE_MASKS=('auto','0','1','0_1')
    def __init__(self,path,core_mask='0'):
        from rknnlite.api import RKNNLite
        self.runtime='rknn-toolkit-lite2'
        try:
            from importlib.metadata import version
            self.runtime_version=version('rknn-toolkit-lite2')
        except Exception:
            self.runtime_version=None
        if core_mask not in self.CORE_MASKS:
            raise ValueError(f'core_mask must be one of {self.CORE_MASKS}')
        self.core_mask_requested=core_mask
        mask=getattr(RKNNLite,'NPU_CORE_AUTO' if core_mask=='auto' else f'NPU_CORE_{core_mask.upper()}')
        self.rt=RKNNLite()
        ret=self.rt.load_rknn(path)
        if ret!=0: raise RuntimeError(f'RKNN load_rknn: {ret}')
        ret=self.rt.init_runtime(core_mask=mask)
        if ret!=0: raise RuntimeError(f'RKNN init_runtime: {ret}; verify driver/runtime')
        self.runtime_library=mapped_runtime_library()
    def _run(self,x):
        result=self.rt.inference(inputs=[x], data_format=['nchw'])
        if result is None: raise RuntimeError('RKNN inference returned None')
        return result
    def infer(self,x):
        """The output of a single-output model (raises for several: never outputs[0] silently)."""
        return single_output(self._run(x))
    def infer_all(self,x):
        """Every output, in the runtime's order, with shape; RKNNLite exposes no output names."""
        return outputs_from(self._run(x))
    def capabilities(self,core_mask=None,timestamps=False):
        """Negotiation record (engine.capability): the core mask is applied but its acceptance
        is unknowable (silent substitution, G0); RKNNLite exposes no request timestamps."""
        return [capability('core_mask',core_mask,UNKNOWN,'runtime substitutes silently; accepted mask '
                           'not queryable (G0)'),
                capability('submission','blocking','inference',
                           'non-blocking rejected: RKNNLite 2.3.2 init_runtime async_mode is a no-op '
                           '(rknn_run always blocks), #21'),
                capability('backend_timestamps',True if timestamps else None,None,
                           'RKNNLite exposes no request timestamps')]
    def close(self): self.rt.release()


def load_tolerance_basis(backend, path='artifacts/tolerance_justification.json',
                         atol=None, rtol=None):
    """The justification embedded in a summary must describe the tolerance the
    harness currently enforces. A stale file (defaults changed, oracle not
    rerun) is flagged, and on the rknn path — whose tolerance claim rests on
    it — the run fails loudly instead of embedding stale evidence.

    Two formats: the small-CNN oracle's (rknn_default_atol/rtol, checked
    against the harness defaults) and per-workload justifications from
    prepare_resnet50.py/prepare_kws.py (atol/rtol for rknn, optional
    ort_atol/ort_rtol for ort), checked against the enforced atol/rtol."""
    p=Path(path)
    if not p.exists():
        return ('heuristic defaults; run scripts/reference_oracle.py to generate '
                'artifacts/tolerance_justification.json')
    basis=json.loads(p.read_text())
    if 'atol' in basis:
        prefix='' if backend=='rknn' else 'ort_'
        recorded=(basis.get(f'{prefix}atol'),basis.get(f'{prefix}rtol'))
        if recorded==(atol,rtol):
            return basis
        msg=(f'{path} justifies {prefix}atol/{prefix}rtol={recorded[0]}/{recorded[1]} '
             f'but this run enforces {atol}/{rtol}')
    elif (basis.get('rknn_default_atol')==RKNN_DEFAULT_ATOL
            and basis.get('rknn_default_rtol')==RKNN_DEFAULT_RTOL):
        return basis
    else:
        msg=(f"{path} records atol={basis.get('rknn_default_atol')}/"
             f"rtol={basis.get('rknn_default_rtol')} but the harness enforces "
             f'{RKNN_DEFAULT_ATOL}/{RKNN_DEFAULT_RTOL}; rerun scripts/reference_oracle.py')
    if backend=='rknn':
        raise SystemExit(f'FAIL: {msg}')
    return {'stale':True,
            'note':f'justification does not match the enforced tolerance: {msg}',
            'recorded':basis}


def percentiles(v):
    a=np.asarray(v,dtype=np.float64)
    return {'median_us':float(np.percentile(a,50)), 'p90_us':float(np.percentile(a,90)),
            'p95_us':float(np.percentile(a,95)), 'p99_us':float(np.percentile(a,99)),
            'min_us':float(np.min(a)), 'max_us':float(np.max(a)),
            'mean_us':float(np.mean(a)), 'stddev_us':float(np.std(a,ddof=1)) if len(a)>1 else None}


def memory_footprint(model_paths=(), status='/proc/self/status'):
    """Process-level peak memory, read ONCE after the measured region (never inside it).
    VmHWM is the peak resident set since process start, so it includes the interpreter,
    NumPy, the runtime libraries and model load. Buffers the RKNN driver allocates outside
    the process (DMA heap / CMA) are not in it: RKNNLite 2.3.2 has no context-memory query and
    the rk3576 kernel's rknpu debugfs has no mm node (checked 2026-11-07), so they stay NOT measured."""
    hwm=None
    try:
        for line in Path(status).read_text().splitlines():
            if line.startswith('VmHWM:'):
                hwm=int(line.split()[1])                    # kB in /proc, i.e. KiB
    except (OSError,ValueError,IndexError):
        pass
    ru=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_kib=ru//1024 if sys.platform=='darwin' else ru        # Linux reports KiB, macOS bytes
    return {'peak_rss_kib':hwm,'ru_maxrss_kib':ru_kib,
            'source':f'{status} VmHWM; getrusage(RUSAGE_SELF).ru_maxrss as a cross-check',
            'model_bytes':{str(m):Path(m).stat().st_size for m in model_paths if m and Path(m).is_file()},
            'covers':'peak resident set of this process since start (interpreter, NumPy, runtime, model load)',
            'not_covered':'NPU / DMA-heap / CMA buffers allocated by the driver outside the process RSS'}


MLPERF_SINGLESTREAM_MIN_QUERIES = 1024  # early MLPerf Inference SingleStream minimum; a reference size, not a compliance claim


def percentile_basis(iterations):
    """How the per-run percentiles were formed, stated in the summary so a reader
    never has to infer it. p99 at the 200-iteration default rests on the top two
    or three samples of a run."""
    return {'samples_per_run':iterations,
            'method':'linear interpolation (numpy.percentile default), per run',
            'reference_sample_size':MLPERF_SINGLESTREAM_MIN_QUERIES,
            'reaches_reference_sample_size':iterations>=MLPERF_SINGLESTREAM_MIN_QUERIES,
            'note':('p90 is reported for comparison with MLPerf SingleStream conventions; this harness '
                    'is not MLPerf LoadGen and no run is an MLPerf result')}


def timed_iteration(backend, x):
    """The measured region: contiguous copy -> synchronous infer -> flatten+argmax.
    Takes no reference data by design: correctness evaluation lives in evaluate()
    so it cannot contaminate the timed boundaries."""
    t0=time.perf_counter_ns()
    prepared=np.array(x, copy=True, dtype=np.float32, order='C')
    t1=time.perf_counter_ns()
    actual=backend.infer(prepared)
    t2=time.perf_counter_ns()
    arr=np.asarray(actual,dtype=np.float32)
    flat=arr.reshape(-1)
    top=int(np.argmax(flat))
    t3=time.perf_counter_ns()
    return ({'preprocess_us':(t1-t0)/1000,'inference_us':(t2-t1)/1000,
             'postprocess_us':(t3-t2)/1000,'total_us':(t3-t0)/1000}, arr, flat, top)


def evaluate(flat, ref, atol, rtol):
    """Output validation: element count, finiteness, tolerance vs reference.
    Runs OUTSIDE the timed region. Never raises on malformed output — a wrong
    shape or NaN is a recorded failure, not a crash."""
    finite=bool(np.isfinite(flat).all())
    shape_ok=bool(flat.size==ref.size)
    err=None
    if shape_ok:
        worst=float(np.max(np.abs(flat-ref)))
        if np.isfinite(worst): err=worst
    correct=bool(shape_ok and finite and np.allclose(flat,ref,atol=atol,rtol=rtol))
    return {'correct':correct,'finite':finite,'shape_ok':shape_ok,'max_abs_error':err}


def run_measurement(backend, backend_name, x, expected, warmup, iterations, repeats, atol, rtol, trace,
                    placement=None):
    """warmup calls are made and discarded before each run's measured batch;
    one extra untimed probe call after each batch records output shape/dtype.
    placement (a Placement, optional) is read just before and just after each
    timed iteration, never inside it."""
    ref=np.asarray(expected,dtype=np.float32).reshape(-1)
    rows=[]; reports=[]
    for run in range(repeats):
        for _ in range(warmup): backend.infer(x)
        batch={k:[] for k in STAGES}
        run_rows=[]
        for i in range(iterations):
            span=uuid.uuid4().hex[:16]                      # outside measured intervals
            before=placement() if placement else None       # outside measured intervals
            durations,arr,flat,top=timed_iteration(backend,x)
            after=placement() if placement else None        # outside measured intervals
            check=evaluate(flat,ref,atol,rtol)              # outside measured intervals
            for k,v in durations.items(): batch[k].append(v)
            row={'run':run,'iteration':i,'trace_id':trace,'span_id':span,
                 'backend':backend_name,'argmax':top,**check,**durations}
            if placement:
                row.update({f'{k}_before':v for k,v in before.items()})
                row.update({f'{k}_after':v for k,v in after.items()})
            run_rows.append(row)
        probe=np.asarray(backend.infer(x))                  # untimed, after the batch
        reports.append({'run':run,'stages':{k:percentiles(v) for k,v in batch.items()},
                        'all_correct':all(r['correct'] for r in run_rows),
                        'output_shape':list(probe.shape),'output_dtype':str(probe.dtype)})
        rows.extend(run_rows)
    return rows, reports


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
    p.add_argument('--tolerance-basis',default='artifacts/tolerance_justification.json',
                   help='justification embedded in the summary; must match the enforced atol/rtol')
    p.add_argument('--core-mask',choices=list(RknnBackend.CORE_MASKS),default='0',
                   help='rknn NPU core mask (requested; the runtime may substitute silently)')
    p.add_argument('--cpus',help="this process's CPU affinity (kernel cpu-list, e.g. 4-7), set before the "
                                 'backend loads and verified via /proc/self/status Cpus_allowed_list')
    p.add_argument('--record-placement',action='store_true',
                   help="per call, outside the timed region: the calling thread's CPU, its cpufreq "
                        "policy's current frequency, and the DDR and NPU devfreq, before and after the call")
    a=p.parse_args()
    if min(a.warmup,a.iterations,a.repeats)<0 or a.iterations==0 or a.repeats==0:
        p.error('iterations/repeats must be positive; warmup must not be negative')
    if a.model is None:
        a.model = 'artifacts/small_cnn.onnx' if a.backend=='ort' else 'artifacts/small_cnn_rk3576.rknn'
    a.atol= a.atol if a.atol is not None else (ORT_DEFAULT_ATOL if a.backend=='ort' else RKNN_DEFAULT_ATOL)
    a.rtol= a.rtol if a.rtol is not None else (ORT_DEFAULT_RTOL if a.backend=='ort' else RKNN_DEFAULT_RTOL)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    x=np.load(a.input,allow_pickle=False).astype(np.float32)
    expected=np.load(a.reference,allow_pickle=False)
    tolerance_basis=load_tolerance_basis(a.backend,a.tolerance_basis,a.atol,a.rtol)
    cpus_requested,allowed=pin(a)                           # before the runtime starts its threads
    backend=OrtBackend(a.model) if a.backend=='ort' else RknnBackend(a.model,a.core_mask)
    placement=Placement() if a.record_placement else None
    trace=uuid.uuid4().hex
    load_pre,freq_pre=loadavg(),cpufreq_snapshot()
    try:
        rows,reports=run_measurement(backend,a.backend,x,expected,
                                     a.warmup,a.iterations,a.repeats,a.atol,a.rtol,trace,placement)
    finally: backend.close()
    load_post,freq_post=loadavg(),cpufreq_snapshot()
    footprint=memory_footprint([a.model])                   # once, after the measured loop
    all_correct=all(r['correct'] for r in rows)
    medians=[r['stages']['inference_us']['median_us'] for r in reports]
    metadata={'schema_version':SCHEMA_VERSION,'utc':datetime.now(timezone.utc).isoformat(),
              'backend':a.backend,'runtime':backend.runtime,
              'runtime_version':backend.runtime_version,
              'runtime_library':getattr(backend,'runtime_library',None),
              'npu_core_mask_requested':getattr(backend,'core_mask_requested',None),
              'npu_core_mask_accepted':None,  # not exposed by RKNNLite; silent substitution possible (see run log)
              'numpy_version':np.__version__,
              **git_provenance(),
              'container_image':os.environ.get('CONTAINER_IMAGE'),
              'container_image_id':os.environ.get('CONTAINER_IMAGE_ID') or None,
              'resolved_packages':resolved_packages(),
              'host':host_provenance(),
              'loadavg_pre':load_pre,'loadavg_post':load_post,
              'cpus_requested':cpus_requested,'cpus_allowed':allowed,
              'cpufreq_pre':freq_pre,'cpufreq_post':freq_post,
              'placement_recorded':placement is not None,
              'trace_id':trace,'platform':platform.platform(),
              'machine':platform.machine(),'python':platform.python_version(),
              'model_file':a.model,'model_sha256':sha(a.model),
              'input_sha256':sha(a.input),'reference_sha256':sha(a.reference),
              'warmup':a.warmup,'iterations':a.iterations,'repeats':a.repeats,
              'percentile_basis':percentile_basis(a.iterations),
              'memory_footprint':footprint,
              'clock':'time.perf_counter_ns','clock_info':str(time.get_clock_info('perf_counter')),
              'atol':a.atol,'rtol':a.rtol,'tolerance_basis':tolerance_basis,
              'all_correct':all_correct,
              'run_inference_median_us':medians,'run_median_range_us':max(medians)-min(medians),
              'run_reports':reports,
              'coverage':{'host_preprocess_copy':'observed wall time',
                          'runtime_inference_call':'observed wall time, includes binding/scheduling overhead',
                          'postprocess_argmax':'observed wall time',
                          'output_validation':'shape, finiteness, tolerance vs stored reference (observed, outside timed region)',
                          'cpu_affinity':(f'requested {a.cpus}, verified (Cpus_allowed_list)' if a.cpus
                                          else 'not requested; Cpus_allowed_list recorded'),
                          'cpu_placement':('per call: calling thread CPU before and after the timed call, '
                                           'read outside it; migration inside the call is not observed'
                                           if placement else 'NOT recorded'),
                          'cpu_frequency':('per call: scaling_cur_freq of that CPU policy before and after '
                                           'the timed call (governor uncontrolled, recorded, never set)'
                                           if placement else 'per invocation only (cpufreq_pre/post snapshots)'),
                          'ddr_npu_frequency':('per call: DDR (dmc) and NPU devfreq cur_freq before and after '
                                               'the timed call (governors uncontrolled)'
                                               if placement else 'NOT recorded'),
                          'npu_execution':'NOT independently observed',
                          'memory_bandwidth':'NOT measured',
                          'memory_footprint':('process peak RSS (VmHWM), read once after the measured loop; '
                                              'NPU/DMA/CMA buffers outside the process NOT measured'),
                          'power':'NOT measured','thermal':'NOT measured'},
              'uncertainty_notes':['No clock calibration or confidence interval claimed',
                                   'Wall-clock measurements include Python/OS jitter',
                                   'Short operations can be dominated by call overhead',
                                   'Each repeat is a separate warmup+measurement batch',
                                   'Load averages are snapshots, not a controlled-environment guarantee']}
    (out/f'{a.backend}_samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/f'{a.backend}_summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'backend':a.backend,'run_inference_median_us':medians,
                      'median_range_us':metadata['run_median_range_us'],
                      'correct':all_correct,'cpus_allowed':allowed,
                      'sample_count':len(rows),'summary':str(out/f'{a.backend}_summary.json')},indent=2))
    if not all_correct:
        bad=sum(1 for r in rows if not r['correct'])
        nonfinite=sum(1 for r in rows if not r['finite'])
        shape_bad=sum(1 for r in rows if not r['shape_ok'])
        raise SystemExit(f'FAIL: {bad}/{len(rows)} samples failed validation '
                         f'(non-finite: {nonfinite}, shape mismatch: {shape_bad}); '
                         'see summary and samples')

if __name__=='__main__': main()
