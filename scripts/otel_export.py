#!/usr/bin/env python3
"""OpenTelemetry export of the streaming pipeline's evidence (issue #3, Stage 8).

Turns one live_eval run (live_run.json + windows.jsonl) into an OTLP/JSON
ExportTraceServiceRequest, and verifies that the traces reconstruct every
window's stage timeline exactly as the JSONL records it. The roadmap's
acceptance (docs/design-wake-word-slice.md, row 8): "Traces reconstruct
per-request stage timelines that match the JSONL evidence exactly."

Mapping (one trace per decision window):
- root span `window`: [t_acquire_ns, t_decision_ns], the frame's acquisition
  instant to the decision;
- five child spans, one per stage in live_eval.STAGES order, each
  [stage_bounds_ns[i], stage_bounds_ns[i + 1]]. A silent window (peak 0)
  has zero-length preprocess, mfcc and inference spans, as recorded.

Clocks. The evidence is CLOCK_MONOTONIC; OTLP span times are Unix-epoch ns.
Span times are monotonic + the run's declared epoch_offset (live_run.json,
start sample) and nothing else: one constant shift per run, never a
per-span estimate. Every span also carries its monotonic bounds as
attributes (harness.mono.start_ns / end_ns), and those are what the verifier
reconstructs from. The offset's own uncertainty is a resource attribute.

Identity. trace_id and span_id are derived deterministically from the run's
windows_sha256, the window index and the span name, so re-exporting the same
evidence gives byte-identical output. They are not random W3C IDs.

Exactness needs Stage 8 instants: a run without stage_bounds_ns on every
window, or without epoch_offset, is refused. Runs recorded before Stage 8
phase 1 (#90) have neither, and inventing either would fabricate timing.

OTLP/JSON encoding. Built from the official opentelemetry-proto messages and
serialized with protobuf's JSON mapping, then adjusted to the OTLP/JSON spec:
traceId / spanId / parentSpanId as lowercase hex (protobuf would emit base64),
enums as integers. verify parses it back through the same schema.

  export RUN_DIR --out OTLP.json
  verify RUN_DIR OTLP.json [--out REPORT.json]
"""
import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

from google.protobuf import json_format
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from live_eval import STAGES    # the one definition of the stage order (Stage 8 phase 1)

SERVICE = 'rk3576-measurement-harness.live_eval'
SCOPE = 'scripts/otel_export.py'
ID_FIELDS = ('traceId', 'spanId', 'parentSpanId')
# the run's provenance, copied onto the trace resource: commit + dirty flag, container image,
# runtime, and every recorded input/output/tool SHA256 (CLAUDE.md's provenance rule)
RESOURCE_KEYS = ('git_commit', 'git_dirty', 'container_image', 'backend', 'runtime', 'runtime_version',
                 'runtime_library', 'model_sha256', 'wav_sha256', 'stream_wav_sha256', 'params_sha256',
                 'capture_binary_sha256', 'script_sha256', 'windows_sha256', 'frames_sha256', 'events_sha256',
                 'capture_pcm_sha256', 'mode', 'source', 'stream', 'burst_ms')


class ExportError(RuntimeError):
    """The run cannot be exported exactly."""


def load_run(run_dir):
    d = Path(run_dir)
    meta = json.loads((d / 'live_run.json').read_text())
    windows = [json.loads(line) for line in (d / 'windows.jsonl').read_text().splitlines() if line.strip()]
    return meta, windows


def check_exportable(meta, windows):
    if not windows:
        raise ExportError('no windows: a run without a pipeline has nothing to trace')
    if not meta.get('epoch_offset') or 'offset_ns' not in (meta['epoch_offset'].get('start') or {}):
        raise ExportError('live_run.json has no epoch_offset: recorded before Stage 8 phase 1 (#90); '
                          'mapping its monotonic times to epoch would be invented')
    if (meta.get('stage_bounds') or {}).get('stages') != list(STAGES):
        raise ExportError(f'live_run.json declares stages {(meta.get("stage_bounds") or {}).get("stages")}, '
                          f'expected {list(STAGES)}')
    for w in windows:
        b = w.get('stage_bounds_ns')
        if not (isinstance(b, list) and len(b) == len(STAGES) + 1 and all(isinstance(t, int) for t in b)):
            raise ExportError(f'window {w.get("window")}: no exact stage_bounds_ns')
        if b != sorted(b):
            raise ExportError(f'window {w["window"]}: stage_bounds_ns not ordered')
        if not (isinstance(w.get('t_acquire_ns'), int) and isinstance(w.get('t_decision_ns'), int)):
            raise ExportError(f'window {w["window"]}: t_acquire_ns / t_decision_ns missing')
        if not (w['t_acquire_ns'] <= b[0] and b[-1] <= w['t_decision_ns']):
            raise ExportError(f'window {w["window"]}: stages fall outside [t_acquire_ns, t_decision_ns]')


def _id(n_bytes, *parts):
    return hashlib.sha256('\x1f'.join(str(p) for p in parts).encode()).digest()[:n_bytes]


def _kv(key, value):
    if isinstance(value, bool):
        v = AnyValue(bool_value=value)
    elif isinstance(value, int):
        v = AnyValue(int_value=value)
    elif isinstance(value, float):
        v = AnyValue(double_value=value)
    elif isinstance(value, (dict, list)):
        v = AnyValue(string_value=json.dumps(value, sort_keys=True))    # e.g. runtime_library {path, sha256}
    else:
        v = AnyValue(string_value=str(value))
    return KeyValue(key=key, value=v)


def _span(trace_id, span_id, parent, name, t0, t1, offset, attrs):
    s = Span(trace_id=trace_id, span_id=span_id, name=name, kind=Span.SPAN_KIND_INTERNAL,
             start_time_unix_nano=t0 + offset, end_time_unix_nano=t1 + offset)
    if parent:
        s.parent_span_id = parent
    s.attributes.extend([_kv('harness.mono.start_ns', t0), _kv('harness.mono.end_ns', t1)]
                        + [_kv(k, v) for k, v in attrs])
    return s


def build_request(meta, windows):
    check_exportable(meta, windows)
    offset = meta['epoch_offset']['start']['offset_ns']
    req = ExportTraceServiceRequest()
    rs = req.resource_spans.add()
    rs.resource.attributes.extend(
        [_kv('service.name', SERVICE),
         _kv('harness.clock', 'CLOCK_MONOTONIC; span times = monotonic + harness.epoch_offset_ns'),
         _kv('harness.epoch_offset_ns', offset),
         _kv('harness.epoch_offset_uncertainty_ns', meta['epoch_offset']['start']['uncertainty_ns'])]
        + [_kv(f'harness.{k}', meta[k]) for k in RESOURCE_KEYS if meta.get(k) is not None])
    ss = rs.scope_spans.add()
    ss.scope.name = SCOPE
    salt = meta.get('windows_sha256') or ''
    for w in windows:
        n = w['window']
        trace_id = _id(16, salt, n)
        root = _id(8, salt, n, 'window')
        ss.spans.append(_span(trace_id, root, None, 'window', w['t_acquire_ns'], w['t_decision_ns'], offset,
                              [('harness.window', n), ('harness.end_sample', w['end_sample']),
                               ('harness.decision', bool(w['decision'])), ('harness.peak', w['peak'])]))
        b = w['stage_bounds_ns']
        for i, stage in enumerate(STAGES):
            ss.spans.append(_span(trace_id, _id(8, salt, n, stage), root, stage, b[i], b[i + 1], offset,
                                  [('harness.window', n), ('harness.stage', stage)]))
    return req


def _ids(obj, convert):
    """Walks an OTLP/JSON dict and converts every trace/span id in place."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ID_FIELDS and isinstance(v, str) and v:
                obj[k] = convert(v)
            else:
                _ids(v, convert)
    elif isinstance(obj, list):
        for v in obj:
            _ids(v, convert)
    return obj


def to_otlp_json(req):
    """OTLP/JSON: protobuf's JSON mapping, ids as lowercase hex, enums as integers."""
    d = json_format.MessageToDict(req, use_integers_for_enums=True)
    return _ids(d, lambda b64: base64.b64decode(b64).hex())


def from_otlp_json(d):
    """The inverse: hex ids back to protobuf's base64, then a schema-checked parse."""
    d = _ids(json.loads(json.dumps(d)), lambda h: base64.b64encode(bytes.fromhex(h)).decode())
    return json_format.ParseDict(d, ExportTraceServiceRequest())


def _attrs(holder):
    """A span's or resource's attributes as {key: value}."""
    out = {}
    for kv in holder.attributes:
        out[kv.key] = getattr(kv.value, kv.value.WhichOneof('value'))
    return out


def verify(meta, windows, otlp):
    """Reconstructs every window's timeline from the OTLP and compares it with
    the JSONL exactly. Returns (ok, report)."""
    try:
        check_exportable(meta, windows)        # the evidence must be exportable to be verifiable
    except ExportError as err:
        return False, {'problems': [str(err)]}
    problems = []
    req = from_otlp_json(otlp)
    if len(req.resource_spans) != 1 or len(req.resource_spans[0].scope_spans) != 1:
        return False, {'problems': ['expected one resource and one scope']}
    resource = _attrs(req.resource_spans[0].resource)
    offset = meta['epoch_offset']['start']['offset_ns']
    if resource.get('harness.epoch_offset_ns') != offset:
        problems.append('resource epoch offset differs from live_run.json')
    traces, ids = {}, set()
    for s in req.resource_spans[0].scope_spans[0].spans:
        a = _attrs(s)
        if s.span_id in ids:
            problems.append(f'duplicate span id {s.span_id.hex()}')
        ids.add(s.span_id)
        if (s.start_time_unix_nano, s.end_time_unix_nano) != (a['harness.mono.start_ns'] + offset,
                                                               a['harness.mono.end_ns'] + offset):
            problems.append(f'window {a.get("harness.window")} {s.name}: epoch time is not monotonic + offset')
        traces.setdefault(s.trace_id, []).append((s, a))
    if len(traces) != len(windows):
        problems.append(f'{len(traces)} traces for {len(windows)} windows')
    by_window = {}
    for spans in traces.values():
        roots = [(s, a) for s, a in spans if s.name == 'window' and not s.parent_span_id]
        if len(roots) != 1:
            problems.append('a trace without exactly one root window span')
            continue
        root, ra = roots[0]
        stages = {a['harness.stage']: a for s, a in spans
                  if s.name != 'window' and s.parent_span_id == root.span_id}
        if sorted(stages) != sorted(STAGES) or len(spans) != len(STAGES) + 1:
            problems.append(f'window {ra["harness.window"]}: stage spans {sorted(stages)}')
            continue
        by_window[ra['harness.window']] = {
            't_acquire_ns': ra['harness.mono.start_ns'], 't_decision_ns': ra['harness.mono.end_ns'],
            'end_sample': ra['harness.end_sample'], 'decision': ra['harness.decision'],
            'stage_bounds_ns': [stages[STAGES[0]]['harness.mono.start_ns']]
                               + [stages[st]['harness.mono.end_ns'] for st in STAGES],
            'contiguous': all(stages[STAGES[i]]['harness.mono.end_ns']
                              == stages[STAGES[i + 1]]['harness.mono.start_ns'] for i in range(len(STAGES) - 1))}
    mismatched = []
    for w in windows:
        r = by_window.get(w['window'])
        want = {'t_acquire_ns': w['t_acquire_ns'], 't_decision_ns': w['t_decision_ns'],
                'end_sample': w['end_sample'], 'decision': bool(w['decision']),
                'stage_bounds_ns': w['stage_bounds_ns'], 'contiguous': True}
        if r != want:
            mismatched.append(w['window'])
    if mismatched:
        problems.append(f'{len(mismatched)} window(s) do not reconstruct exactly; first {mismatched[:5]}')
    report = {'windows': len(windows), 'traces': len(traces), 'spans': len(ids),
              'reconstructed_exactly': len(windows) - len(mismatched), 'epoch_offset_ns': offset,
              'problems': problems}
    return not problems, report


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('run_dir')
    e.add_argument('--out', required=True)
    v = sub.add_parser('verify')
    v.add_argument('run_dir')
    v.add_argument('otlp')
    v.add_argument('--out')
    a = p.parse_args()
    meta, windows = load_run(a.run_dir)
    if a.cmd == 'export':
        try:
            req = build_request(meta, windows)
        except ExportError as err:
            raise SystemExit(f'FAIL: {err}')
        Path(a.out).write_text(json.dumps(to_otlp_json(req), indent=1) + '\n')
        print(json.dumps({'windows': len(windows), 'spans': len(req.resource_spans[0].scope_spans[0].spans),
                          'out': a.out}))
        return
    ok, report = verify(meta, windows, json.loads(Path(a.otlp).read_text()))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report))
    if not ok:
        sys.exit(1)


if __name__ == '__main__':
    main()
