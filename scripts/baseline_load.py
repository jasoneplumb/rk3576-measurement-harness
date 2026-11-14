#!/usr/bin/env python3
"""Board-side arm for the consolidated ROCK 4D baseline (issue #107).

One arm is one detached process that needs no ssh while it runs. It records
its own boundaries on the board's clocks, so the power window is defined by
the board, not by a login.

  run --pass P --arm NAME --out DIR [--config C]
      idle arm: sleep for settle + window + tail seconds.
      load arm: pin the process, load the whole corpus into memory, open one
      RKNNLite context, make the warm-up calls, then run the corpus cyclically
      and back to back (benchmark.timed_iteration: copy -> synchronous call ->
      argmax) until settle + window + tail seconds have passed. After every
      call, outside the timed region, one CLOCK_MONOTONIC stamp is taken.
      Writes DIR/arm.json and, for a load arm, DIR/calls.jsonl.
  verify [--config C]
      every pinned artifact exists and hashes as configured; exit 1 otherwise.
  versions --out FILE [--config C]
      the software versions of this board, read once.

Before and after the arm, scripts/drift_mark.py's snapshot (frequencies,
thermal zones, network counters, residency) is recorded as provenance, and
`pgrep` is checked for another project's processes: the board is shared.

`inference_us` is synchronous call wall time, never accelerator execution
time. Nothing here measures power: the meter is on the bench host.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import drift_mark
from baseline_analyze import ARM_JSON, CALLS, CONFIG, arm_seconds, load_config, sha256_file, tag

LIB_VERSION = re.compile(rb'librknnrt version: ([^\x00\n]+)')


def anchor():
    """One (wall, monotonic) pair, read back to back. perf_counter_ns is
    CLOCK_MONOTONIC on Linux, the clock every call stamp uses."""
    return {'wall_ns': time.time_ns(), 'perf_ns': time.perf_counter_ns()}


def foreign_processes(pattern):
    """Other projects' processes matching `pattern`, kernel threads excluded
    ('PID [name]': the board's [blkcg_punt_bio] always matches 'cg_'). The
    pattern travels in the environment, never argv, so pgrep cannot match its
    own caller's command line."""
    env = dict(os.environ, BASELINE_FOREIGN=pattern)
    r = subprocess.run(['sh', '-c', 'pgrep -af "$BASELINE_FOREIGN"'], env=env,
                       capture_output=True, text=True)
    return [l for l in r.stdout.splitlines()
            if l.strip() and not re.fullmatch(r'\d+ \[[^\]]*\]', l.strip())]


def boot_id():
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        return None


def pinned_artifacts(cfg):
    """{path: configured sha256} for everything the board must hold."""
    c, g = cfg['corpus'], cfg['golden']
    out = {c['inputs']: c['inputs_sha256'], c['labels_csv']: c['labels_csv_sha256'],
           c['manifest']: c['manifest_sha256'], g['input']: g['input_sha256'],
           g['reference']: g['reference_sha256'], g['tolerance_basis']: g['tolerance_basis_sha256'],
           cfg['runtime']['librknnrt_path']: cfg['runtime']['librknnrt_sha256']}
    out.update({a['model']: a['model_sha256'] for a in cfg['arms'].values() if a['kind'] == 'load'})
    return out


def stale_artifacts(expected, digest=sha256_file):
    """Pure: the entries whose file is missing or hashes differently."""
    out = {}
    for path, want in expected.items():
        try:
            now = digest(path)
        except OSError:
            now = 'missing'
        if now != want:
            out[path] = {'configured': want, 'now': now}
    return out


def run_loop(backend, x, seconds, timed_iteration, clock=time.perf_counter_ns):
    """The measured loop. Returns (span start anchor, call rows).

    The corpus is walked cyclically; a row holds the image index, the top-1,
    the four timed_iteration durations and one stamp taken after the call
    returned, outside its timed region. The loop ends at the first stamp at
    least `seconds` after the start anchor."""
    rows = []
    n_images = len(x)
    start = anchor()
    deadline = start['perf_ns'] + int(seconds * 1e9)
    n = 0
    while True:
        i = n % n_images
        durations, _, _, top = timed_iteration(backend, x[i:i + 1])
        t = clock()
        rows.append((n, i, top, t, durations))
        n += 1
        if t >= deadline:
            return start, rows


def run(a):
    cfg = load_config(a.config)
    spec = cfg['arms'][a.arm]
    seconds = arm_seconds(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pattern = cfg['board']['foreign_process_pattern']
    from benchmark import git_provenance, loadavg
    rec = {'tag': tag(a.pass_, a.arm), 'pass': a.pass_, 'arm': a.arm, 'kind': spec['kind'],
           'config': a.config, 'config_sha256': sha256_file(a.config),
           'script_sha256': sha256_file(__file__), **git_provenance(),
           'boot_id': boot_id(), 'utc_start': datetime.now(timezone.utc).isoformat(),
           'arm_seconds': seconds, 'window': cfg['window'],
           'clock': 'time.perf_counter_ns (CLOCK_MONOTONIC) per call; time.time_ns in the anchors',
           'clock_info': str(time.get_clock_info('perf_counter')),
           'foreign_pattern': pattern, 'foreign_pre': foreign_processes(pattern),
           'loadavg_pre': loadavg()}

    if spec['kind'] == 'idle':
        rec['pre'] = drift_mark.mark(f'{rec["tag"]}_pre')
        start = anchor()
        time.sleep(seconds)
        end = anchor()
    else:
        import numpy as np
        from benchmark import (RknnBackend, host_provenance, memory_footprint, parse_cpu_list,
                               cpus_allowed, resolved_packages, timed_iteration)
        load = cfg['load']
        requested = parse_cpu_list(load['cpus'])
        os.sched_setaffinity(0, requested)          # before the runtime starts its threads
        allowed = cpus_allowed()
        if allowed != requested:
            raise SystemExit(f'FAIL: process may run on cpus {allowed}, requested {requested}')
        x = np.load(cfg['corpus']['inputs'], allow_pickle=False).astype(np.float32, copy=False)
        if len(x) != cfg['corpus']['images']:
            raise SystemExit(f'FAIL: corpus holds {len(x)} images, configured {cfg["corpus"]["images"]}')
        backend = RknnBackend(spec['model'], load['core_mask'])
        try:
            for _ in range(load['warmup']):
                backend.infer(x[0:1])
            rec['pre'] = drift_mark.mark(f'{rec["tag"]}_pre')
            start, rows = run_loop(backend, x, seconds, timed_iteration)
            end = anchor()
        finally:
            backend.close()
        with (out / CALLS).open('w') as f:
            for n, i, top, t, d in rows:
                f.write(json.dumps({'n': n, 'index': i, 'top1': top, 't_end_ns': t, **d}) + '\n')
        rec.update({
            'model_file': spec['model'], 'model_sha256': sha256_file(spec['model']),
            'inputs_sha256': sha256_file(cfg['corpus']['inputs']),
            'runtime': backend.runtime, 'runtime_version': backend.runtime_version,
            'runtime_library': backend.runtime_library,
            'npu_core_mask_requested': backend.core_mask_requested,
            'npu_core_mask_accepted': None,     # not exposed by RKNNLite
            'cpus_requested': requested, 'cpus_allowed': allowed,
            'warmup': load['warmup'], 'calls': len(rows), 'numpy_version': np.__version__,
            'resolved_packages': resolved_packages(), 'host': host_provenance(),
            'memory_footprint': memory_footprint([spec['model']]),
            'timing': 'benchmark.timed_iteration; inference_us is synchronous call wall time, '
                      'not accelerator time'})

    rec['span'] = {'start': start, 'end': end}
    rec['post'] = drift_mark.mark(f'{rec["tag"]}_post')
    rec.update({'foreign_post': foreign_processes(pattern), 'loadavg_post': loadavg(),
                'utc_end': datetime.now(timezone.utc).isoformat(), 'complete': True})
    (out / ARM_JSON).write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: rec.get(k) for k in ('tag', 'kind', 'calls', 'git_commit', 'git_dirty',
                                               'foreign_pre', 'foreign_post')}))


def verify(a):
    cfg = load_config(a.config)
    model = (Path('/proc/device-tree/model').read_text().replace('\x00', '').strip()
             if Path('/proc/device-tree/model').exists() else '')
    stale = stale_artifacts(pinned_artifacts(cfg))
    ok = not stale and cfg['board']['device_tree_model_contains'] in model
    print(json.dumps({'device_tree_model': model, 'stale_artifacts': stale,
                      'config_sha256': sha256_file(a.config), 'ok': ok}, indent=1))
    raise SystemExit(0 if ok else 1)


def command(argv):
    """A command's stripped stdout, or None when it is absent or fails."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def library_version(path):
    """The version string librknnrt carries in its own bytes."""
    try:
        m = LIB_VERSION.search(Path(path).read_bytes())
    except OSError:
        return None
    return m.group(1).decode(errors='replace').strip() if m else None


def versions(a):
    from benchmark import git_provenance, host_provenance, resolved_packages
    cfg = load_config(a.config)
    lib = cfg['runtime']['librknnrt_path']
    os_release = {}
    for line in (command(['cat', '/etc/os-release']) or '').splitlines():
        k, sep, v = line.partition('=')
        if sep:
            os_release[k] = v.strip('"')
    dpkg = command(['dpkg-query', '-W', '-f', '${Package}=${Version}\n']) or ''
    keep = re.compile(r'^(linux-image|linux-headers|u-boot|radxa|rknpu|rknn|rockchip|firmware|'
                      r'python3(\.\d+)?=|libc6=|systemd=|alsa-utils|aic8800)', re.I)
    prov = Path(cfg['vendor']['provenance'])
    out = {'utc': datetime.now(timezone.utc).isoformat(), **git_provenance(),
           'boot_id': boot_id(), 'boot_time': command(['uptime', '-s']),
           'os_release': os_release, 'kernel_release': platform.release(),
           'kernel_version': platform.version(), 'machine': platform.machine(),
           'kernel_cmdline': command(['cat', '/proc/cmdline']),
           'host': host_provenance(), 'python': platform.python_version(),
           'python_packages': resolved_packages(),
           'librknnrt': {'path': lib, 'sha256': sha256_file(lib) if Path(lib).exists() else None,
                         'version_string': library_version(lib)},
           'rknpu_driver_version': command(['sudo', '-n', 'cat', '/sys/kernel/debug/rknpu/version']),
           'rknpu_driver_source': 'sudo -n cat /sys/kernel/debug/rknpu/version; None when unreadable '
                                  '(the vendor control log also prints it)',
           'vendor_binary': {'path': cfg['vendor']['binary'],
                             'sha256': (sha256_file(cfg['vendor']['binary'])
                                        if Path(cfg['vendor']['binary']).exists() else None),
                             'provenance': json.loads(prov.read_text()) if prov.exists() else None},
           'dpkg_selected': sorted(l for l in dpkg.splitlines() if keep.match(l)),
           'dpkg_all_count': len(dpkg.splitlines()),
           'dpkg_all_sha256': hashlib.sha256(dpkg.encode()).hexdigest(),
           'governors': drift_mark.frequencies('/')[0]}
    Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('kernel_release', 'python', 'librknnrt',
                                           'rknpu_driver_version')}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    rp = sub.add_parser('run')
    rp.add_argument('--pass', dest='pass_', required=True)
    rp.add_argument('--arm', required=True)
    rp.add_argument('--out', required=True)
    vp = sub.add_parser('verify')
    sp = sub.add_parser('versions')
    sp.add_argument('--out', required=True)
    for parser in (rp, vp, sp):
        parser.add_argument('--config', default=CONFIG)
    a = p.parse_args()
    {'run': run, 'verify': verify, 'versions': versions}[a.cmd](a)


if __name__ == '__main__':
    main()
