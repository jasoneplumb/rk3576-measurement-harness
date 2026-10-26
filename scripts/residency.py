#!/usr/bin/env python3
"""KWS Stage 6 (issue #3): power-state residency counters, read from sysfs
and procfs without root (docs/preregistration-kws-stage6.md). Stdlib only, so
it runs unchanged on the board and on the host.

These are OS-reported counters, **not power**. Energy is NOT measured in
Stage 6: no counter here is converted to watts or joules.

  cpuidle     per CPU and idle state: entries (usage) and residency (time, us)
  cpufreq     per policy: time at each frequency (10 ms units), transitions
  devfreq     per device (NPU, GPU, VOP, DDR): time at each frequency (ms)
  runtime_pm  per matched device: runtime status, active and suspended ms
  interrupts  per line: count per CPU (/proc/interrupts)
  stat        /proc/stat: per-CPU jiffies, context switches, interrupts
  process     per pid and thread: voluntary and involuntary context
              switches, user and system clock ticks (a delta reports the
              main thread and the sum over threads alive at both snapshots)

  snapshot --out F [--pid P ...]   one JSON snapshot, stamped with CLOCK_MONOTONIC
  delta A B [--out F]              differences, rates, and shares between two
"""
import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

RUNTIME_PM_GLOBS = ('sys/devices/platform/*npu*', 'sys/devices/platform/*sai*')
CPUIDLE_FIELDS = (('usage', 'usage'), ('time_us', 'time'), ('above', 'above'), ('below', 'below'),
                  ('rejected', 'rejected'), ('disable', 'disable'))
PROCESS_FIELDS = ('voluntary_ctxt_switches', 'nonvoluntary_ctxt_switches', 'utime', 'stime')


def read(path):
    """A sysfs/procfs file's text, or None when it is absent or unreadable
    (some attributes raise EIO, e.g. the NPU's autosuspend_delay_ms)."""
    try:
        return Path(path).read_text()
    except OSError:
        return None


def read_int(path):
    text = read(path)
    try:
        return int(text.strip()) if text is not None else None
    except ValueError:
        return None


# --- parsers (pure) -------------------------------------------------------------

def parse_time_in_state(text):
    """cpufreq stats/time_in_state: '<kHz> <10 ms units>' per line."""
    out = {}
    for line in (text or '').splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def parse_trans_stat(text):
    """devfreq trans_stat: one row per frequency ('*' marks the current one),
    transition counts, then the time at that frequency in ms as the last
    column; a final 'Total transition : N' line."""
    time_ms, total = {}, None
    for line in (text or '').splitlines():
        m = re.match(r'^\s*\*?\s*(\d+)\s*:\s*(.*)$', line)
        if m:
            cols = m.group(2).split()
            if cols and cols[-1].isdigit():
                time_ms[m.group(1)] = int(cols[-1])
            continue
        m = re.match(r'^\s*Total transition\s*:\s*(\d+)', line)
        if m:
            total = int(m.group(1))
    return {'time_ms': time_ms, 'total_trans': total}


def parse_interrupts(text):
    """/proc/interrupts -> {line: {'per_cpu': [...], 'desc': str}}. Lines with
    fewer counters than CPUs (Err, Mis) keep what they have."""
    lines = (text or '').splitlines()
    if not lines:
        return {}
    ncpu = len(lines[0].split())
    out = {}
    for line in lines[1:]:
        if ':' not in line:
            continue
        key, rest = line.split(':', 1)
        tokens = rest.split()
        counts = []
        while tokens and len(counts) < ncpu and tokens[0].isdigit():
            counts.append(int(tokens.pop(0)))
        out[key.strip()] = {'per_cpu': counts, 'desc': ' '.join(tokens)}
    return out


def parse_proc_stat(text):
    """/proc/stat -> per-CPU jiffies (user nice system idle iowait irq softirq
    steal), plus the ctxt, intr (total), and processes counters."""
    out = {'cpu': {}}
    for line in (text or '').splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0].startswith('cpu'):
            out['cpu'][parts[0]] = [int(v) for v in parts[1:9]]
        elif parts[0] in ('ctxt', 'processes'):
            out[parts[0]] = int(parts[1])
        elif parts[0] == 'intr':
            out['intr'] = int(parts[1])
    return out


def parse_task_status(text):
    out = {}
    for line in (text or '').splitlines():
        if line.startswith(('voluntary_ctxt_switches:', 'nonvoluntary_ctxt_switches:')):
            k, v = line.split(':', 1)
            out[k] = int(v)
    return out


def parse_task_stat(text):
    """utime, stime (clock ticks) from /proc/<pid>/task/<tid>/stat; the comm
    field may contain spaces, so split after its closing parenthesis."""
    if not text or ')' not in text:
        return None
    fields = text.rsplit(')', 1)[1].split()
    return {'utime': int(fields[11]), 'stime': int(fields[12])}


# --- snapshot -------------------------------------------------------------------

def cpuidle(root):
    out = {}
    cpus = Path(root, 'sys/devices/system/cpu')
    for cpu in sorted(cpus.glob('cpu[0-9]*'), key=lambda p: int(p.name[3:])):
        states = []
        for s in sorted((cpu / 'cpuidle').glob('state[0-9]*'), key=lambda p: int(p.name[5:])):
            rec = {'state': s.name, 'name': (read(s / 'name') or '').strip(),
                   'latency_us': read_int(s / 'latency'), 'residency_us': read_int(s / 'residency')}
            for key, fname in CPUIDLE_FIELDS:
                rec[key] = read_int(s / fname)
            states.append(rec)
        if states:
            out[cpu.name] = states
    return out


def cpufreq(root):
    out = {}
    for p in sorted(Path(root, 'sys/devices/system/cpu/cpufreq').glob('policy*')):
        out[p.name] = {'related_cpus': (read(p / 'related_cpus') or '').strip(),
                       'governor': (read(p / 'scaling_governor') or '').strip(),
                       'cur_khz': read_int(p / 'scaling_cur_freq'),
                       'time_in_state': parse_time_in_state(read(p / 'stats/time_in_state')),
                       'total_trans': read_int(p / 'stats/total_trans')}
    return out


def devfreq(root):
    out = {}
    for d in sorted(Path(root, 'sys/class/devfreq').glob('*')):
        out[d.name] = {'governor': (read(d / 'governor') or '').strip(), 'cur_freq': read_int(d / 'cur_freq'),
                       **parse_trans_stat(read(d / 'trans_stat'))}
    return out


def runtime_pm(root, globs=RUNTIME_PM_GLOBS):
    out = {}
    for pattern in globs:
        for d in sorted(Path(root).glob(pattern)):
            power = d / 'power'
            if not power.is_dir():
                continue
            out[d.name] = {'status': (read(power / 'runtime_status') or '').strip(),
                           'active_ms': read_int(power / 'runtime_active_time'),
                           'suspended_ms': read_int(power / 'runtime_suspended_time')}
    return out


def process(root, pid):
    """Context switches and CPU ticks of one process, per thread (tid), so a
    delta can use only the threads alive at both snapshots: a thread that
    exits in between takes its counters with it."""
    threads = {}
    for t in sorted(Path(root, 'proc', str(pid), 'task').glob('*')):
        st = parse_task_status(read(t / 'status'))
        ticks = parse_task_stat(read(t / 'stat'))
        if not st or ticks is None:
            continue                       # the thread exited between listing and reading
        threads[t.name] = {'voluntary_ctxt_switches': st.get('voluntary_ctxt_switches', 0),
                           'nonvoluntary_ctxt_switches': st.get('nonvoluntary_ctxt_switches', 0), **ticks}
    return {'threads': threads} if threads else None


def snapshot(root='/', pids=()):
    """Every counter at one instant. monotonic_ns brackets the reads (taken
    before them); the reads themselves take a few ms, negligible against the
    minutes-long intervals they delimit."""
    t = time.monotonic_ns()
    return {'monotonic_ns': t, 'utc': datetime.now(timezone.utc).isoformat(),
            'clock_ticks_per_s': os.sysconf('SC_CLK_TCK'),
            'cpuidle': cpuidle(root), 'cpufreq': cpufreq(root), 'devfreq': devfreq(root),
            'runtime_pm': runtime_pm(root), 'interrupts': parse_interrupts(read(Path(root, 'proc/interrupts'))),
            'stat': parse_proc_stat(read(Path(root, 'proc/stat'))),
            'process': {str(p): process(root, p) for p in pids}}


# --- delta (pure) ---------------------------------------------------------------

def _diff(a, b):
    return None if a is None or b is None else b - a


def _shares(a, b):
    """Per-key difference of two {key: cumulative} maps and each key's share
    of the total difference."""
    d = {k: b[k] - a.get(k, 0) for k in b}
    total = sum(d.values())
    return {k: {'delta': v, 'share': (v / total if total else None)} for k, v in d.items()}


def delta(a, b):
    """Rates and shares over the interval between snapshots a and b. Shares of
    time are fractions of the interval (cpuidle) or of the counter's own total
    (cpufreq, devfreq, runtime PM); busy_share is 1 minus the idle states'
    share, i.e. everything that is not in an idle state, not CPU load."""
    elapsed = (b['monotonic_ns'] - a['monotonic_ns']) / 1e9
    if elapsed <= 0:
        raise ValueError('snapshot b does not follow snapshot a')
    out = {'elapsed_s': elapsed, 'cpuidle': {}, 'cpufreq': {}, 'devfreq': {}, 'runtime_pm': {}}
    for cpu, states_b in b['cpuidle'].items():
        states_a = {s['state']: s for s in a['cpuidle'].get(cpu, [])}
        per, idle_share = [], 0.0
        for s in states_b:
            sa = states_a.get(s['state'])
            if sa is None:
                continue
            entries, t_us = _diff(sa['usage'], s['usage']), _diff(sa['time_us'], s['time_us'])
            share = None if t_us is None else t_us / 1e6 / elapsed
            idle_share += share or 0.0
            per.append({'state': s['state'], 'name': s['name'], 'entries': entries,
                        'entries_per_s': None if entries is None else entries / elapsed,
                        'time_s': None if t_us is None else t_us / 1e6, 'share': share,
                        'above': _diff(sa.get('above'), s.get('above')),
                        'below': _diff(sa.get('below'), s.get('below'))})
        out['cpuidle'][cpu] = {'states': per, 'idle_share': idle_share, 'busy_share': 1.0 - idle_share,
                               'entries_per_s': sum(p['entries_per_s'] or 0.0 for p in per)}
    for pol, pb in b['cpufreq'].items():
        pa = a['cpufreq'].get(pol)
        if pa:
            out['cpufreq'][pol] = {'related_cpus': pb['related_cpus'], 'governor': pb['governor'],
                                   'khz': _shares(pa['time_in_state'], pb['time_in_state']),
                                   'transitions': _diff(pa['total_trans'], pb['total_trans'])}
    for dev, db in b['devfreq'].items():
        da = a['devfreq'].get(dev)
        if da:
            out['devfreq'][dev] = {'governor': db['governor'], 'hz': _shares(da['time_ms'], db['time_ms']),
                                   'transitions': _diff(da['total_trans'], db['total_trans'])}
    for dev, rb in b['runtime_pm'].items():
        ra = a['runtime_pm'].get(dev)
        if ra:
            act, sus = _diff(ra['active_ms'], rb['active_ms']), _diff(ra['suspended_ms'], rb['suspended_ms'])
            out['runtime_pm'][dev] = {'status_a': ra['status'], 'status_b': rb['status'],
                                      'active_ms': act, 'suspended_ms': sus,
                                      'active_share': (act / (act + sus) if act is not None and sus is not None
                                                       and act + sus else None)}
    irq = {}
    for line, ib in b['interrupts'].items():
        ia = a['interrupts'].get(line)
        if ia and len(ia['per_cpu']) == len(ib['per_cpu']):
            n = sum(ib['per_cpu']) - sum(ia['per_cpu'])
            if n:
                irq[line] = {'desc': ib['desc'], 'count': n, 'per_s': n / elapsed,
                             'per_cpu': [y - x for x, y in zip(ia['per_cpu'], ib['per_cpu'])]}
    out['interrupts'] = dict(sorted(irq.items(), key=lambda kv: -kv[1]['count']))
    out['stat'] = {}
    for k in ('ctxt', 'intr', 'processes'):
        n = _diff(a['stat'].get(k), b['stat'].get(k))
        out['stat'][k] = {'delta': n, 'per_s': None if n is None else n / elapsed}
    out['process'] = {}
    for pid, pb in b.get('process', {}).items():
        pa = a.get('process', {}).get(pid)
        if not (pa and pb):
            continue
        common = sorted(set(pa['threads']) & set(pb['threads']), key=int)

        def rates(tids):
            out_ = {}
            for k in PROCESS_FIELDS:
                n = sum(pb['threads'][t][k] - pa['threads'][t][k] for t in tids)
                out_[k] = {'delta': n, 'per_s': n / elapsed}
            return out_
        out['process'][pid] = {'main_thread': rates([pid]) if pid in common else None,
                               'common_threads': rates(common), 'threads_common': len(common),
                               'threads_a': len(pa['threads']), 'threads_b': len(pb['threads'])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snapshot')
    s.add_argument('--out', required=True)
    s.add_argument('--pid', type=int, action='append', default=[])
    s.add_argument('--root', default='/')
    d = sub.add_parser('delta')
    d.add_argument('a')
    d.add_argument('b')
    d.add_argument('--out')
    a = p.parse_args()
    if a.cmd == 'snapshot':
        Path(a.out).write_text(json.dumps(snapshot(a.root, a.pid), indent=1) + '\n')
    else:
        result = delta(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text()))
        text = json.dumps(result, indent=1) + '\n'
        if a.out:
            Path(a.out).write_text(text)
        else:
            print(text, end='')


if __name__ == '__main__':
    main()
