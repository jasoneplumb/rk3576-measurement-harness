#!/usr/bin/env python3
"""Portable engine interface v0.1 (issue #14; docs/design-engine-interface.md).

The pieces of the designed interface that the harness implements today:

- outputs: every output tensor of a call, in order, with its shape
  (OutputTensor; the backends' infer_all). infer() stays the single-output
  path and refuses a multi-output model, so outputs[0] is never taken
  silently.
- clocks: timestamps carry their namespace. The engine namespace is
  time.perf_counter_ns (CLOCK_MONOTONIC on Linux); a backend namespace is
  whatever clock a backend reports in. Stamps from different namespaces
  cannot be subtracted, and in artifacts every timestamp field is declared in
  run.json's clock metadata (a documented convention, not frozen schema, until
  #15's promotion checklist passes).
- capabilities: requested, accepted, rejected and unknown are recorded
  separately; a value the runtime does not report is unknown, never assumed.
- request states: created -> prepared -> submitted -> completed -> collected,
  with error and cancelled terminal.
- conformance: check_run_dir() validates an engine run directory's
  run.json / requests.jsonl / analysis.json and the timing semantics of its
  rows. Stdlib only, so it runs anywhere the artifacts are.

  check DIR [DIR ...]   report conformance problems; exit nonzero on any
"""
import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

# --- outputs ----------------------------------------------------------------------


class MultipleOutputsError(RuntimeError):
    """infer() was asked for 'the' output of a model that returns several."""


@dataclass(frozen=True)
class OutputTensor:
    index: int              # position in the runtime's output order
    name: object            # str where the runtime exposes it, else None (RKNNLite does not)
    shape: tuple
    dtype: str
    data: object            # the array as the runtime returned it


def outputs_from(arrays, names=None):
    """Every array of one call, in runtime order, as OutputTensors."""
    names = list(names) if names is not None else [None] * len(arrays)
    if len(names) != len(arrays):
        raise ValueError(f'{len(arrays)} outputs but {len(names)} names')
    return tuple(OutputTensor(i, n, tuple(getattr(a, 'shape', ())), str(getattr(a, 'dtype', type(a).__name__)), a)
                 for i, (a, n) in enumerate(zip(arrays, names)))


def single_output(arrays):
    """The one output of a single-output call; refuses anything else."""
    if len(arrays) != 1:
        raise MultipleOutputsError(f'model returned {len(arrays)} outputs; use infer_all() for every output')
    return arrays[0]


# --- clocks -----------------------------------------------------------------------

class CrossDomainError(ValueError):
    """Arithmetic between timestamps from different clock namespaces."""


def engine_clock():
    """The engine namespace's declaration, as recorded in run.json."""
    info = time.get_clock_info('perf_counter')
    return {'namespace': 'engine', 'source': 'time.perf_counter_ns', 'implementation': info.implementation,
            'monotonic': info.monotonic, 'resolution_s': info.resolution, 'unit': 'ns', 'sync': 'reference',
            'fields': ['t_submit_ns', 't_complete_ns']}


@dataclass(frozen=True)
class Stamp:
    namespace: str
    value: int
    unit: str = 'ns'

    def __sub__(self, other):
        if not isinstance(other, Stamp):
            return NotImplemented
        if (self.namespace, self.unit) != (other.namespace, other.unit):
            raise CrossDomainError(f'{self.namespace}[{self.unit}] - {other.namespace}[{other.unit}]: '
                                   'no cross-domain arithmetic')
        return self.value - other.value


def engine_now():
    return Stamp('engine', time.perf_counter_ns())


# --- capabilities -----------------------------------------------------------------

UNKNOWN = object()          # the runtime does not report what it accepted
CAPABILITY_STATUS = ('accepted', 'rejected', 'unknown', 'not_requested')


def capability(name, requested, accepted=UNKNOWN, note=None):
    """One negotiated capability. accepted: the value the backend reports or
    the engine verified; None means rejected (not supported or not applied);
    UNKNOWN means applied but unverifiable (e.g. RKNN core masks, G0)."""
    if requested is None:
        status, acc = 'not_requested', None
    elif accepted is UNKNOWN:
        status, acc = 'unknown', None
    elif accepted is None:
        status, acc = 'rejected', None
    else:
        status, acc = 'accepted', accepted
    return {'name': name, 'requested': requested, 'accepted': acc, 'status': status, 'note': note}


# --- request states -----------------------------------------------------------------

STATES = ('created', 'prepared', 'submitted', 'completed', 'collected', 'error', 'cancelled')
TERMINAL = ('collected', 'error', 'cancelled')
TRANSITIONS = {'created': ('prepared', 'error', 'cancelled'), 'prepared': ('submitted', 'error', 'cancelled'),
               'submitted': ('completed', 'error'), 'completed': ('collected', 'error')}


def advance(state, new):
    """The next state of a request, or ValueError for an illegal transition."""
    if new not in TRANSITIONS.get(state, ()):
        raise ValueError(f'illegal request transition {state} -> {new}')
    return new


# --- conformance (stdlib) ---------------------------------------------------------

ROW_KEYS = ('arm', 'repeat', 'context_id', 'seq', 't_submit_ns', 't_complete_ns', 'latency_us',
            'correct', 'finite', 'shape_ok', 'max_abs_error')
RUN_KEYS = ('schema_version', 'git_commit', 'git_dirty', 'backend', 'model_sha256', 'input_sha256',
            'reference_sha256', 'configuration', 'coverage', 'arm_order_per_repeat')
LATENCY_ATOL_US = 1e-3      # latency_us is (t_complete - t_submit) / 1000, as stored


def declared_fields(run):
    """{timestamp field: namespace} from run.json. Schema multicontext-0.3+
    declares clocks explicitly; earlier runs declare one engine clock
    ('clock': 'time.perf_counter_ns'), which covers the t_*_ns fields only."""
    if 'clocks' in run:
        return {f: c['namespace'] for c in run['clocks'].values() for f in c.get('fields', [])}
    if run.get('clock') == 'time.perf_counter_ns':
        return {'t_submit_ns': 'engine', 't_complete_ns': 'engine'}
    return {}


def timestamp_like(key):
    return key.startswith(('t_', 'backend_t_')) and key.endswith(('_ns', '_us'))


def check_rows(rows, run):
    """Row schema, identity and timing semantics."""
    out, seen, declared = [], {}, declared_fields(run)
    cfg = run.get('configuration', {})
    for n, r in enumerate(rows):
        tag = f'row {n + 1}'
        missing = [k for k in ROW_KEYS if k not in r]
        if missing:
            out.append(f'{tag}: missing {missing}')
            continue
        key = (r['arm'], r['repeat'], r['context_id'])
        seen.setdefault(key, []).append(r['seq'])
        t0, t1 = r['t_submit_ns'], r['t_complete_ns']
        if not (isinstance(t0, int) and isinstance(t1, int)):
            out.append(f'{tag}: engine timestamps must be integer ns')
        elif t1 < t0:
            out.append(f'{tag}: t_complete_ns < t_submit_ns')
        elif not math.isclose(r['latency_us'], (t1 - t0) / 1000, abs_tol=LATENCY_ATOL_US):
            out.append(f'{tag}: latency_us {r["latency_us"]} != (t_complete - t_submit)/1000')
        for k in r:
            if timestamp_like(k) and k not in declared:
                out.append(f'{tag}: timestamp field {k} not declared in run.json clocks')
        if r['correct'] is True and not (r['finite'] is True and r['shape_ok'] is True):
            out.append(f'{tag}: correct=true but finite/shape_ok not both true')
    want = {(arm, rep) for arm in cfg.get('arms', []) for rep in range(cfg.get('repeats', 0))}
    got = {(a, rep) for a, rep, _ in seen}
    if want and got != want:
        out.append(f'arm executions {sorted(got - want)} unexpected, {sorted(want - got)} missing')
    for (arm, rep, ctx), seqs in sorted(seen.items(), key=str):
        if sorted(seqs) != list(range(cfg.get('requests_per_context', len(seqs)))):
            out.append(f'{arm} repeat {rep} {ctx}: seq not exactly 0..{cfg.get("requests_per_context", "?")}-1')
    masks = cfg.get('arm_masks', {})
    for arm in cfg.get('arms', []):
        for rep in range(cfg.get('repeats', 0)):
            ctxs = sorted(c for a, r_, c in seen if (a, r_) == (arm, rep))
            if arm in masks and len(ctxs) != len(masks[arm]):
                out.append(f'{arm} repeat {rep}: {len(ctxs)} contexts, {len(masks[arm])} requested')
    return out


def check_run(run):
    out = [f'run.json: missing {k}' for k in RUN_KEYS if k not in run]
    cov = run.get('coverage', {})
    if not any('NOT' in str(v) for v in cov.values()):
        out.append('run.json: coverage map has no NOT measured / NOT observed entry')
    clocks = run.get('clocks')
    if clocks is not None:
        if 'engine' not in clocks or clocks['engine'].get('namespace') != 'engine':
            out.append('run.json: clocks must declare the engine namespace')
        for name, c in clocks.items():
            for k in ('namespace', 'unit', 'sync', 'fields'):
                if k not in c:
                    out.append(f'run.json: clock {name} lacks {k}')
        owners = {}
        for name, c in clocks.items():
            for f in c.get('fields', []):
                owners.setdefault(f, []).append(name)
        out += [f'run.json: field {f} declared in {o}' for f, o in owners.items() if len(o) > 1]
    elif not declared_fields(run):
        out.append('run.json: no clock declaration')
    if run.get('git_dirty') is not False:
        out.append(f"run.json: git_dirty is {run.get('git_dirty')!r}, not false")
    return out


def check_run_dir(d, reanalyze=None):
    """Conformance problems of one engine run directory (empty list: conforms).
    reanalyze (optional): a function (rows, configuration) -> analysis dict;
    when given, analysis.json must equal it (reproducible from the rows)."""
    d = Path(d)
    try:
        run = json.loads((d / 'run.json').read_text())
        rows = [json.loads(line) for line in (d / 'requests.jsonl').read_text().splitlines() if line.strip()]
        analysis = json.loads((d / 'analysis.json').read_text())
    except (OSError, ValueError) as e:
        return [f'{d}: unreadable artifacts ({e})']
    out = check_run(run) + check_rows(rows, run)
    if reanalyze is not None and reanalyze(rows, run['configuration']) != analysis:
        out.append('analysis.json is not reproducible from requests.jsonl')
    return [f'{d}: {m}' for m in out]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['check'])
    p.add_argument('dirs', nargs='+')
    p.add_argument('--reanalyze', action='store_true',
                   help='also require analysis.json == multicontext_experiment.analyze(rows) (needs NumPy)')
    a = p.parse_args()
    reanalyze = None
    if a.reanalyze:
        from multicontext_experiment import analyze
        reanalyze = analyze
    problems = [m for d in a.dirs for m in check_run_dir(d, reanalyze)]
    for m in problems:
        print(m)
    print(f"{'FAIL' if problems else 'PASS'}: {len(a.dirs)} run director{'y' if len(a.dirs) == 1 else 'ies'}, "
          f'{len(problems)} problem(s)')
    if problems:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
