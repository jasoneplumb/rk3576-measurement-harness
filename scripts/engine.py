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
  run.json's clock metadata (frozen schema as of multicontext-0.5: #15's
  promotion checklist passed in full, docs/results-nonblocking-promotion.md).
- capabilities: requested, accepted, rejected and unknown are recorded
  separately; a value the runtime does not report is unknown, never assumed.
- request states: created -> prepared -> submitted -> completed -> collected,
  with error and cancelled terminal.
- submission: blocking (submit, wait and collect are one call) or
  non-blocking (#48: the handoff returns before completion, which is
  observed separately); non-blocking rows add t_submit_return_ns and
  t_collected_ns, all in the engine namespace.
- conformance: check_run_dir() validates an engine run directory's
  run.json / requests.jsonl / analysis.json and the timing semantics of its
  rows. Stdlib only, so it runs anywhere the artifacts are.

  check DIR [DIR ...]       report conformance problems; exit nonzero on any
  promotion DIR [DIR ...]   evaluate #15's schema-promotion checklist over runs of
                            both backends; prints the verdict per item (an
                            evaluation, not a gate: exit 0 either way)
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


NONBLOCKING_FIELDS = ('t_submit_return_ns', 't_collected_ns')   # non-blocking boundaries (#48)


def engine_clock(extra_fields=()):
    """The engine namespace's declaration, as recorded in run.json. extra_fields:
    further engine-namespace fields a run carries (non-blocking: NONBLOCKING_FIELDS)."""
    info = time.get_clock_info('perf_counter')
    return {'namespace': 'engine', 'source': 'time.perf_counter_ns', 'implementation': info.implementation,
            'monotonic': info.monotonic, 'resolution_s': info.resolution, 'unit': 'ns', 'sync': 'reference',
            'fields': ['t_submit_ns', 't_complete_ns', *extra_fields]}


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
        if cfg.get('submission') == 'nonblocking':
            out += [f'{tag}: {m}' for m in nonblocking_boundary_problems(r)]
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


def nonblocking_boundary_problems(r):
    """A non-blocking row's event boundaries (#48), all engine-namespace integer
    ns: the handoff returns no earlier than it starts, and the output is
    collected no earlier than completion was observed. Completion may precede
    the handoff's return (the callback can run first), so that order is free."""
    missing = [k for k in NONBLOCKING_FIELDS if k not in r]
    if missing:
        return [f'non-blocking row missing {missing}']
    if not all(isinstance(r[k], int) for k in NONBLOCKING_FIELDS):
        return ['non-blocking boundaries must be integer ns']
    out = []
    if isinstance(r['t_submit_ns'], int) and r['t_submit_return_ns'] < r['t_submit_ns']:
        out.append('t_submit_return_ns < t_submit_ns')
    if isinstance(r['t_complete_ns'], int) and r['t_collected_ns'] < r['t_complete_ns']:
        out.append('t_collected_ns < t_complete_ns')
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


# --- schema promotion (#15) --------------------------------------------------------

BACKENDS = ('rknn', 'ort')
SUBMISSIONS = ('blocking', 'nonblocking')    # configuration.submission; runs before #48 are blocking


def promotion(dirs, reanalyze=None):
    """#15's checklist: the clock-namespace convention becomes schema only if
    every item passes, over runs of both backends.
      1 timestamps with unambiguous provenance in both backends: every run
        declares the engine clock and a backend clock, every timestamp field
        in its rows is declared exactly once, and at least one backend
        actually emits backend-namespace timestamps (else that half of the
        convention is untested);
      2 cross-domain arithmetic prevented by metadata: field ownership is
        disjoint across namespaces in every run, and a context-scoped
        backend clock is declared per context;
      3 event boundaries survive blocking and non-blocking submission: at
        least one conforming run of each kind (configuration.submission;
        a non-blocking run's rows carry its extra boundaries, checked by
        check_rows);
      4 the conformance suite validates both backends' artifacts."""
    runs = []
    for d in dirs:
        run = json.loads((Path(d) / 'run.json').read_text())
        rows = [json.loads(line) for line in (Path(d) / 'requests.jsonl').read_text().splitlines() if line.strip()]
        cfg = run.get('configuration', {})
        runs.append({'dir': str(d), 'run': run, 'rows': rows, 'backend': cfg.get('backend', 'rknn'),
                     'mode': cfg.get('execution_mode', 'threads'), 'submission': cfg.get('submission', 'blocking'),
                     'problems': check_run_dir(d, reanalyze)})
    backends = {r['backend'] for r in runs}

    def item1():
        detail = {}
        for r in runs:
            clocks = r['run'].get('clocks') or {}
            declared = declared_fields(r['run'])
            used = {k for row in r['rows'] for k in row if timestamp_like(k)}
            detail[r['dir']] = {'engine': (clocks.get('engine') or {}).get('implementation'),
                                'backend_sync': (clocks.get('backend') or {}).get('sync'),
                                'undeclared': sorted(used - set(declared)),
                                'backend_fields_emitted': sorted(set((clocks.get('backend') or {}).get('fields', []))
                                                                 & {k for row in r['rows'] for k in row})}
        ok = (backends >= set(BACKENDS)
              and all(v['engine'] and v['backend_sync'] and not v['undeclared'] for v in detail.values())
              and any(v['backend_fields_emitted'] for v in detail.values()))
        return ok, detail

    def item2():
        detail = {}
        for r in runs:
            clocks = r['run'].get('clocks') or {}
            owners = {}
            for name, c in clocks.items():
                for f in c.get('fields', []):
                    owners.setdefault(f, []).append(name)
            backend = clocks.get('backend') or {}
            per_context = backend.get('scope') != 'context' or '<context_id>' in backend.get('namespace', '')
            detail[r['dir']] = {'shared_fields': sorted(f for f, o in owners.items() if len(o) > 1),
                                'context_scoped_namespace_ok': per_context, 'clocks_declared': bool(clocks)}
        return all(v['clocks_declared'] and not v['shared_fields'] and v['context_scoped_namespace_ok']
                   for v in detail.values()), detail

    def item3():
        kinds = {b: sorted({f"{r['mode']}/{r['submission']}" for r in runs if r['backend'] == b})
                 for b in sorted(backends)}
        present = {s: any(r['submission'] == s for r in runs) for s in SUBMISSIONS}
        conforming = {s: any(r['submission'] == s and not r['problems'] for r in runs) for s in SUBMISSIONS}
        return all(conforming.values()), {'modes_by_backend': kinds,
                                          'blocking_present': present['blocking'],
                                          'nonblocking_present': present['nonblocking'],
                                          'conforming': conforming,
                                          'note': 'non-blocking: ORT run_async (#48); RKNNLite async_mode is '
                                                  'a no-op, so RKNN submits blocking only (#21)'}

    def item4():
        detail = {r['dir']: r['problems'] for r in runs}
        return backends >= set(BACKENDS) and not any(detail.values()), {
            'backends': sorted(backends), 'problems': {k: v for k, v in detail.items() if v}}

    items = {}
    for name, fn in (('1_timestamps_unambiguous_both_backends', item1),
                     ('2_cross_domain_prevented_by_metadata', item2),
                     ('3_event_boundaries_blocking_and_nonblocking', item3),
                     ('4_conformance_both_backends', item4)):
        ok, detail = fn()
        items[name] = {'pass': bool(ok), 'detail': detail}
    return {'items': items, 'promote': all(v['pass'] for v in items.values()),
            'runs': [{'dir': r['dir'], 'backend': r['backend'], 'mode': r['mode'], 'submission': r['submission'],
                      **declarations(r['run'], r['rows'])}
                     for r in runs]}


def declarations(run, rows):
    """What a run declared about itself: negotiated capability statuses over
    all contexts, the backend clock, worker clocks and CPUs (process mode),
    and whether backend timestamps, where declared, are on every row and in
    call order within each context."""
    contexts = [caps for arm in (run.get('capabilities') or {}).get('per_arm_contexts', {}).values() for caps in arm]

    def statuses(name):
        return sorted({c['status'] for caps in contexts for c in caps if c['name'] == name})
    workers = [w for e in (run.get('executions') or []) for w in e['processes']]
    fields = ((run.get('clocks') or {}).get('backend') or {}).get('fields', [])
    ordered = None
    if fields:
        by = {}
        for r in rows:
            by.setdefault((r['arm'], r['repeat'], r['context_id']), []).append(r)
        ordered = all(all(f in r for f in fields) for r in rows) and all(
            [r['backend_t_start_us'] for r in sorted(v, key=lambda r: r['seq'])]
            == sorted(r['backend_t_start_us'] for r in v) for v in by.values())
    return {'core_mask_status': statuses('core_mask'), 'backend_timestamps_status': statuses('backend_timestamps'),
            'backend_clock_sync': ((run.get('clocks') or {}).get('backend') or {}).get('sync'),
            'workers': len(workers), 'worker_clocks': sorted({w['clock'] for w in workers}),
            'worker_cpus': sorted({json.dumps(w['cpus_allowed']) for w in workers}),
            'backend_times_complete_and_ordered': ordered}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['check', 'promotion'])
    p.add_argument('dirs', nargs='+')
    p.add_argument('--reanalyze', action='store_true',
                   help='also require analysis.json == multicontext_experiment.analyze(rows) (needs NumPy)')
    p.add_argument('--out', help='promotion: also write the full report as JSON')
    a = p.parse_args()
    reanalyze = None
    if a.reanalyze:
        from multicontext_experiment import analyze
        reanalyze = analyze
    if a.cmd == 'promotion':
        report = promotion(a.dirs, reanalyze)
        if a.out:
            Path(a.out).write_text(json.dumps(report, indent=2) + '\n')
        for name, v in report['items'].items():
            print(f"{'PASS' if v['pass'] else 'FAIL'}  {name}")
        print(f"promote clock-namespace metadata to schema: {'YES' if report['promote'] else 'NO'}")
        return
    problems = [m for d in a.dirs for m in check_run_dir(d, reanalyze)]
    for m in problems:
        print(m)
    print(f"{'FAIL' if problems else 'PASS'}: {len(a.dirs)} run director{'y' if len(a.dirs) == 1 else 'ies'}, "
          f'{len(problems)} problem(s)')
    if problems:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
