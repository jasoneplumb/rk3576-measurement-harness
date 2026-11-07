#!/usr/bin/env python3
"""KWS Stage 4b (issue #3): live microphone acquisition through the edge-audio
ingest boundary, replacing Stage 4's file playback (docs/results-kws-stage4b.md).

The capture process is artifacts/ea_capture (capture/ea_capture.c, built by
scripts/build_capture.sh against the edge-audio submodule). It runs one
edge-audio stream fed either by the ES8388 microphone (ALSA card rockchipes8388, 16 kHz
mono S16_LE) or by a WAV released in real time (digital injection: the same
core, queue, consumer, and pipe, minus the microphone). Its stdout carries one
56-byte record per frame (320 samples follow) or event; this module reads them.

Two clocks, declared and never mixed:
  capture sample clock  edge-audio's first_sample_index: samples since the
                        stream started, advanced across announced loss so it
                        stays aligned to capture time (edge-audio D-09).
                        Window ends, decisions, and gaps live here.
  host monotonic clock  CLOCK_MONOTONIC in ns (C clock_gettime and Python
                        time.monotonic_ns(), one clock in one boot of one
                        machine). Acquisition and decision instants live here.
Each frame record joins them once: t_acquire is the monotonic instant at which
the capture process held the block ending at first_sample_index + 320.

Acquisition-to-decision latency, per evaluated window ending at capture sample
e: t_decision - t_acquire(block ending at e), both CLOCK_MONOTONIC, where
t_decision is taken right after the detector has emitted its state for that
window (fire or not). It spans the consumer wake, the pipe, the ring buffer,
x / max(x), MFCC, the synchronous inference call, the softmax, and the
detector, plus any queueing when the pipeline is behind. It does not include
the codec's own conversion delay or the DMA period before the driver
publishes the block (see t_hw, reported separately).

  --mode soak     microphone through edge-audio only: per-frame records,
                  events, and the capture run record; no model.
  --mode run      the frozen Stage 4 detector fed by live capture (--source
                  alsa) or by digital injection (--source wav).
  --mode analyze  integrity, clock mapping, latency, and the comparisons with
                  Stage 4, from the raw records only.
  --mode recompute  (Stage 6) every window of a saved run evaluated again,
                  offline and continuously, from the run's delivered audio:
                  logits compared bit for bit, decisions replayed.

Stage 6 (duty cycling, docs/preregistration-kws-stage6.md) adds two knobs and
one latency. --burst-ms T makes the evaluator sleep on an absolute
CLOCK_MONOTONIC schedule and drain the pipe every T ms instead of reading
each frame as it arrives; records are still handled one at a time in
capture order, so every window sees exactly the samples it would have seen
continuously, and only its evaluation instant moves. --period/--buffer
(above) set the ALSA period, i.e. how often the driver wakes the capture
thread. Sample-to-decision latency, per window ending at capture sample e:
t_decision - t_capture(e), where t_capture(e) = t_hw - (hw_pos - e) / 16 kHz
is when sample e was captured according to the driver's own (hardware
position, timestamp) pair; unlike acq_to_decision_us it includes the time a
sample waits in the DMA buffer before the driver publishes its period, which
a long period lengthens. The nominal rate is used across the backlog (at
most one buffer): +37 ppm over 1 s is 37 us.
"""
import argparse
import fcntl
import json
import os
import struct
import subprocess
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import (OrtBackend, RknnBackend, cpufreq_snapshot, git_provenance, host_provenance, loadavg,
                       memory_footprint, parse_cpu_list, percentiles, pin, resolved_packages, sha)
from fp16_output_stage import softmax
from mfcc import SAMPLE_RATE, MfccFrontEnd, waveform
from pipeline_eval import MFCC_SOURCE, STAGE2
from residency import delta as residency_delta, snapshot as residency_snapshot
from stream_eval import (HOP, PARAMS, RING_CAPACITY, STREAMS_JSON, TIMED, WARMUP, WINDOW, RingBuffer,
                         detector_from, latency_summary, ledger, rate_per_hour, read_segments, score_ledger,
                         segments_csv, window_ends)

FRAME = 320                                        # edge-audio K-06: 20 ms at 16 kHz
RECORD = struct.Struct('<IIQQqqqII')               # capture/ea_capture.c struct rec
REC_FRAME, REC_EVENT = 1, 2
FLAG_DISCONTINUITY, FLAG_CLIPPED, FLAG_SILENT, FLAG_NO_ANCHOR = 1, 2, 4, 256
EVENT_KINDS = {1: 'QUEUE_OVERFLOW', 2: 'DISCONTINUITY', 3: 'ADAPTER_FAULT'}
CAPTURE_BIN = Path('artifacts/ea_capture')
CAPTURE_PROVENANCE = Path('artifacts/ea_capture.provenance.json')
# Stage 8 (#3): each window's stage boundaries, in order; stage_bounds_ns has len(STAGES) + 1 instants
STAGES = ('ring', 'preprocess', 'mfcc', 'inference', 'postprocess')
EPOCH_OFFSET_SAMPLES = 9
# ALSA cards by card ID, never by number: enumeration order changes per boot (#81).
ES8388_CARD = 'rockchipes8388'
ES8388_PCM = f'hw:CARD={ES8388_CARD},DEV=0'
STAGE4_PARAMS_SHA256 = '2c277491d61bd37a505134418e6ff939eb250f87e3c4d7d3af001db6f6deedac'   # frozen in Stage 4
WARMUP_SEED = 7
ALIGN_MIN_SCORE, ALIGN_MAX_DRIFT_PPM = 0.3, 1000.0   # registered for the played-back reference
FRAMES, WINDOWS, EVENTS, RUN, PCM = 'frames.jsonl', 'windows.jsonl', 'events.jsonl', 'live_run.json', 'capture.wav'
CAPTURE_META = 'capture_meta.json'
FRAME_RECORD_BYTES = 56 + FRAME * 2
BURST_PIPE_BYTES = 1 << 20                         # Linux's default pipe-max-size: ~30 s of frames
F_SETPIPE_SZ = getattr(fcntl, 'F_SETPIPE_SZ', 1031)
F_GETPIPE_SZ = getattr(fcntl, 'F_GETPIPE_SZ', 1032)

assert RECORD.size == 56


# --- the record stream (pure) -------------------------------------------------

def parse_record(buf):
    """One 56-byte record -> dict. Frame and event fields share the layout of
    capture/ea_capture.c's struct rec."""
    typ, flags, index, value, t_acq, t_hw, t_pop, backlog, depth = RECORD.unpack(buf)
    if typ == REC_FRAME:
        return {'type': 'frame', 'index': index, 'hw_pos': value, 't_acquire_ns': t_acq, 't_hw_ns': t_hw,
                't_pop_ns': t_pop, 'backlog': backlog, 'depth': depth,
                'discontinuity': bool(flags & FLAG_DISCONTINUITY), 'clipped': bool(flags & FLAG_CLIPPED),
                'silent': bool(flags & FLAG_SILENT), 'anchored': not flags & FLAG_NO_ANCHOR}
    if typ == REC_EVENT:
        kind = EVENT_KINDS.get(flags, f'UNKNOWN_{flags}')
        detail = {'QUEUE_OVERFLOW': 'frames_dropped', 'DISCONTINUITY': 'gap_samples'}.get(kind, 'code')
        return {'type': 'event', 'kind': kind, 'at_sample': index, detail: value, 'events_dropped': depth}
    raise ValueError(f'unknown record type {typ}')


def read_exact(f, n):
    """n bytes from a pipe, or b'' at a clean end of stream; a torn record raises."""
    chunks, got = [], 0
    while got < n:
        b = f.read(n - got)
        if not b:
            if got:
                raise EOFError(f'record torn after {got} of {n} bytes')
            return b''
        chunks.append(b)
        got += len(b)
    return b''.join(chunks)


def records(f):
    """Yields (record, samples) from a capture stream; samples is None for events."""
    while True:
        head = read_exact(f, RECORD.size)
        if not head:
            return
        r = parse_record(head)
        samples = None
        if r['type'] == 'frame':
            body = read_exact(f, FRAME * 2)
            if not body:
                raise EOFError('frame record without samples')
            samples = np.frombuffer(body, '<i2')
        yield r, samples


def split_records(buf):
    """Complete records at the front of a byte buffer -> ([(record, samples)],
    the unconsumed tail). A frame record is complete only with its samples."""
    out, pos = [], 0
    while len(buf) - pos >= RECORD.size:
        r = parse_record(buf[pos:pos + RECORD.size])
        size = FRAME_RECORD_BYTES if r['type'] == 'frame' else RECORD.size
        if len(buf) - pos < size:
            break
        samples = None
        if r['type'] == 'frame':
            samples = np.frombuffer(buf[pos + RECORD.size:pos + size], '<i2')
        out.append((r, samples))
        pos += size
    return out, buf[pos:]


def burst_records(fd, burst_ns, clock=time.monotonic_ns, sleep=time.sleep, read=os.read):
    """Stage 6 burst evaluation: yields (record, samples) like records(), but
    the pipe is drained only at t0 + k * burst_ns on CLOCK_MONOTONIC (k = 1,
    2, ...). Between drains the evaluator sleeps; frames wait in the pipe
    (and, if it fills, in edge-audio's bounded queue). Each record carries
    the drain instant (t_read_ns) and the burst number k. A late drain does
    not shift the schedule: the next deadline stays on the grid, and missed
    deadlines are drained back to back. fd must be non-blocking."""
    t0, k, buf = clock(), 0, b''
    while True:
        k += 1
        wait = t0 + k * burst_ns - clock()
        if wait > 0:
            sleep(wait / 1e9)
        eof = False
        while True:
            try:
                chunk = read(fd, BURST_PIPE_BYTES)
            except BlockingIOError:
                break
            if not chunk:
                eof = True
                break
            buf += chunk
        t_read = clock()
        recs, buf = split_records(buf)
        for r, samples in recs:
            r['t_read_ns'], r['burst'] = t_read, k
            yield r, samples
        if eof:
            if buf:
                raise EOFError(f'record torn: {len(buf)} bytes left at end of stream')
            return


def capture_instant_ns(r, end):
    """When capture sample `end` was captured, on CLOCK_MONOTONIC, from the
    driver's (hardware position, timestamp) pair in the frame record that
    completed it: t_hw - (hw_pos - end) / rate. None when the record holds no
    hardware position (the WAV source records hw_pos = 0 and its scheduled
    release as t_hw) or no timestamp (snd_pcm_status failed)."""
    if not r['t_hw_ns'] or r['hw_pos'] < end:
        return None
    return r['t_hw_ns'] - (r['hw_pos'] - end) * 1_000_000_000 // SAMPLE_RATE


def due_windows(segment_start, before, after, window=WINDOW, hop=HOP):
    """Window ends e in (before, after] on the capture clock's hop grid (e a
    multiple of hop, as Stage 4's 16000, 16640, ...) whose whole window
    [e - window, e) lies at or after segment_start, the first sample after the
    last announced loss. Windows that would straddle lost samples are never
    evaluated."""
    if window % hop:
        raise ValueError('window must be a whole number of hops')
    first = max(before + 1, segment_start + window)
    first = -(-first // hop) * hop
    return list(range(first, after + 1, hop))


def detector_step(detector, prev_end, end, probs):
    """The frozen Stage 4 detector, one window. Its N-window mean assumes
    consecutive windows, so the history is cleared whenever this window does
    not directly follow the previous evaluated one (a gap); the refractory
    period stays on the capture clock, which advances across gaps."""
    if prev_end is not None and end - prev_end != HOP:
        detector.history.clear()
    return detector.update(end, probs)


def replay(ends, probs, params):
    """Offline replay of the online detector over recorded windows."""
    d, prev, out = detector_from(params), None, []
    for end, p in zip(ends, probs):
        out.append(detector_step(d, prev, end, p))
        prev = end
    return out


def loss_accounting(frames, events, frame=FRAME):
    """Checks the delivered frames against the announced loss. The capture
    clock must start at 0 and strictly increase; every jump between
    consecutive frames (and before the first) must carry discontinuity=true
    and equal the loss the events announce for that interval: DISCONTINUITY
    gap_samples plus QUEUE_OVERFLOW frames_dropped x frame, keyed by
    at_sample. Events may arrive after the frame they explain (an overflow
    episode is announced when it ends), so matching is by index, not order."""
    announced = sorted((e['at_sample'], e.get('gap_samples', 0) + e.get('frames_dropped', 0) * frame)
                       for e in events if e['kind'] in ('DISCONTINUITY', 'QUEUE_OVERFLOW'))
    gaps, unexplained, unflagged, flag_without_gap, non_monotonic, j = [], 0, 0, 0, 0, 0
    expect = 0
    for f in frames:
        idx = f['index']
        if idx < expect:
            non_monotonic += 1
            continue
        gap = idx - expect
        claimed = 0
        while j < len(announced) and announced[j][0] < idx:
            if announced[j][0] >= expect:
                claimed += announced[j][1]
            j += 1
        if gap:
            gaps.append({'at_sample': expect, 'samples': gap, 'announced': claimed,
                         'flagged': f['discontinuity']})
            unexplained += abs(gap - claimed)
            unflagged += not f['discontinuity']
        elif f['discontinuity']:
            flag_without_gap += 1
        expect = idx + frame
    announced_total = sum(v for _, v in announced)
    after_last = sum(v for at, v in announced if at >= expect)    # loss announced with no later frame
    return {'frames': len(frames), 'samples_delivered': len(frames) * frame, 'capture_clock_end': expect,
            'gaps': gaps, 'lost_samples': sum(g['samples'] for g in gaps), 'announced_loss_samples': announced_total,
            'unexplained_loss_samples': unexplained, 'announced_after_last_frame_samples': after_last,
            'gaps_without_discontinuity_flag': unflagged, 'discontinuity_flag_without_gap': flag_without_gap,
            'non_monotonic_frames': non_monotonic, 'unanchored_frames': sum(not f['anchored'] for f in frames),
            'adapter_faults': sum(e['kind'] == 'ADAPTER_FAULT' for e in events),
            'clean': not gaps and not announced and not flag_without_gap and not non_monotonic
            and all(f['anchored'] for f in frames)
            and not any(e['kind'] == 'ADAPTER_FAULT' for e in events)}


def clock_fit(index, t_ns, nominal=SAMPLE_RATE):
    """Least-squares t = a + b * index over (capture-clock index, CLOCK_MONOTONIC
    ns) pairs: the capture clock's rate measured against the host monotonic
    clock, its offset from nominal in ppm, and the residuals (jitter of the
    pairing, not of the samples)."""
    x = np.asarray(index, np.float64)
    y = np.asarray(t_ns, np.float64)
    if len(x) < 2:
        return None
    xm, ym = x.mean(), y.mean()
    b = float(np.dot(x - xm, y - ym) / np.dot(x - xm, x - xm))
    resid = (y - ym) - b * (x - xm)
    rate = 1e9 / b
    return {'pairs': len(x), 'rate_hz': rate, 'ppm_vs_nominal': (rate / nominal - 1) * 1e6,
            'span_s': float((y[-1] - y[0]) / 1e9), 'residual_us': {
                'std': float(resid.std() / 1e3), 'max_abs': float(np.abs(resid).max() / 1e3)}}


def distribution_us(values):
    if not len(values):
        return None
    a = np.asarray(values, np.float64)
    return {'n': len(a), 'median_us': float(np.median(a)), 'p95_us': float(np.percentile(a, 95)),
            'p99_us': float(np.percentile(a, 99)), 'min_us': float(a.min()), 'max_us': float(a.max()),
            'mean_us': float(a.mean())}


def cpufreq_khz():
    """Current frequency of every cpufreq policy, {policy: kHz}; read after a
    window's decision instant, so it never enters the latency."""
    out = {}
    for p in sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*')):
        try:
            out[p.name] = int((p / 'scaling_cur_freq').read_text())
        except (OSError, ValueError):
            pass
    return out


def by_frequency(windows, policy='policy4', key='acq_to_decision_us'):
    """Descriptive: a latency distribution per observed frequency of one
    cpufreq policy (the governor is not controlled; ondemand needs no root)."""
    groups = {}
    for w in windows:
        khz = (w.get('cpufreq_khz') or {}).get(policy)
        groups.setdefault(khz, []).append(w[key])
    return {str(k): distribution_us(v) for k, v in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0]))}


def over_hop_episodes(windows, t_read, hop_us=HOP / SAMPLE_RATE * 1e6):
    """Post hoc, descriptive. Consecutive windows whose L_ad exceeds one hop
    form an episode; the later ones are catch-up behind the first. The
    first window's cause: 'inference_call' (its synchronous call alone
    exceeded a hop), 'evaluator_read' (its frame waited before the
    evaluator read it: t_read - t_acquire over half a hop), or else
    'window_compute' (the window's own stages, e.g. at a low CPU frequency).
    t_read maps a window's end sample to its frame's t_read_ns."""
    episodes, current = [], None
    for w in windows:
        if w['acq_to_decision_us'] <= hop_us:
            current = None
            continue
        if current is None:
            wait_us = (t_read[w['end_sample']] - w['t_acquire_ns']) / 1e3
            cause = ('inference_call' if w['inference_us'] > hop_us else
                     'evaluator_read' if wait_us > hop_us / 2 else 'window_compute')
            current = {'first_window': w['window'], 'end_sample': w['end_sample'], 'cause': cause,
                       'windows': 0, 'max_acq_to_decision_us': 0.0, 'first_inference_us': w['inference_us'],
                       'first_read_wait_us': wait_us}
            episodes.append(current)
        current['windows'] += 1
        current['max_acq_to_decision_us'] = max(current['max_acq_to_decision_us'], w['acq_to_decision_us'])
    return episodes


def level_dbfs(samples):
    """Frame RMS in dBFS, edge-audio's section 7.1 formula (x / 32768)."""
    x = np.asarray(samples, np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(x * x)))
    return -np.inf if rms == 0 else 20 * np.log10(rms)


# --- played-back reference: alignment (pure) ---------------------------------

def xcorr_lag(reference, captured, max_lag):
    """Lag L in [0, max_lag] maximizing the normalized correlation of
    captured[L:L + len(reference)] with reference (FFT, float64)."""
    r = np.asarray(reference, np.float64)
    c = np.asarray(captured[:len(r) + max_lag], np.float64)
    r = r - r.mean()
    n = 1 << int(np.ceil(np.log2(len(c) + len(r))))
    corr = np.fft.irfft(np.fft.rfft(c, n) * np.conj(np.fft.rfft(r, n)), n)[:max_lag + 1]
    energy = np.convolve(c * c, np.ones(len(r)), 'valid')[:max_lag + 1]
    score = corr / np.sqrt(np.maximum(energy, 1e-12) * np.dot(r, r))
    lag = int(np.argmax(score))
    return lag, float(score[lag])


def align_playback(reference, captured, probe=2 * SAMPLE_RATE, search=60 * SAMPLE_RATE, tail_search=SAMPLE_RATE):
    """Where the reference stream sits in a capture of its acoustic playback:
    the capture-clock index of reference sample 0 (from its first `probe`
    samples, searched over the first `search` capture samples), and the
    playback-vs-capture clock ratio from a second probe at the reference's
    end. Capture index of reference sample i = offset + i * ratio, to within
    a few samples: a probe is matched by one integer lag, and the clocks
    drift inside it (100 ppm over 2 s is 3 samples), far below the 40 ms hop
    that decisions fall on."""
    ref, cap = np.asarray(reference), np.asarray(captured)
    start, s0 = xcorr_lag(ref[:probe], cap, min(search, len(cap) - probe))
    tail = len(ref) - probe
    expect = start + tail
    lo = max(0, expect - tail_search)
    end, s1 = xcorr_lag(ref[tail:], cap[lo:], min(2 * tail_search, len(cap) - lo - probe))
    end += lo
    ratio = (end - start) / tail
    return {'offset_samples': start, 'ratio': ratio, 'drift_ppm': (ratio - 1) * 1e6,
            'start_score': s0, 'end_lag_samples': end, 'end_score': s1}


def map_segments(segments, offset, ratio, capture_end):
    """The Stage 4 manifest moved onto the capture clock, with 'room'
    segments for the capture before and after the played stream so every
    window has a majority segment."""
    def at(i):
        return int(round(offset + i * ratio))
    out = [{**s, 'stream_start': at(s['stream_start']), 'stream_end': at(s['stream_end'])} for s in segments]
    lead = [{'segment': -1, 'kind': 'room', 'label': segments[0]['label'], 'label_name': 'room', 'source': 'room',
             'samples': out[0]['stream_start'], 'stream_start': 0, 'stream_end': out[0]['stream_start']}]
    tail = [{'segment': len(segments), 'kind': 'room', 'label': segments[0]['label'], 'label_name': 'room',
             'source': 'room', 'samples': capture_end - out[-1]['stream_end'], 'stream_start': out[-1]['stream_end'],
             'stream_end': capture_end}]
    return lead + out + tail


def alignment_accepted(al, min_score=ALIGN_MIN_SCORE, max_drift_ppm=ALIGN_MAX_DRIFT_PPM):
    """The registered rule: both probes reach min_score and the drift is
    within +-max_drift_ppm; otherwise the comparison is declared failed."""
    return bool(al['start_score'] >= min_score and al['end_score'] >= min_score
                and abs(al['drift_ppm']) <= max_drift_ppm)


def exactness(reference, captured, lag):
    """Sample-by-sample identity of captured[lag:lag + len(reference)] with
    the reference: the fraction identical, the first differing index, the
    largest difference. None if the capture does not cover the reference."""
    ref = np.asarray(reference, np.int64)
    cap = np.asarray(captured, np.int64)[lag:lag + len(ref)]
    if lag < 0 or len(cap) < len(ref):
        return None
    d = cap - ref
    diff = np.flatnonzero(d)
    return {'samples': len(ref), 'identical_fraction': float(np.mean(d == 0)),
            'first_difference': int(diff[0]) if len(diff) else None, 'max_abs_difference': int(np.abs(d).max())}


def compare_playback(events, decisions, s4_events, s4_decisions):
    """The registered played-back comparison with Stage 4, paired by event:
    misses by exact McNemar on the 200 positives; false activations attributed
    to the stream (the room before and after it excluded, reported apart) by
    the exact conditional binomial test at equal exposure (the same stream);
    latency on events both hit, on each run's sample clock."""
    from corpus_eval import mcnemar_exact
    ex = {e['segment']: e for e in s4_events if e['kind'] == 'positive'}
    ey = {e['segment']: e for e in events if e['kind'] == 'positive'}
    if set(ex) != set(ey):
        raise ValueError('the two ledgers do not hold the same positive events')
    hit = {k: (ex[k]['decision_end'] is not None, ey[k]['decision_end'] is not None) for k in ex}
    s4_only = sorted(k for k, (a, b) in hit.items() if a and not b)
    pb_only = sorted(k for k, (a, b) in hit.items() if b and not a)
    both = sorted(k for k, (a, b) in hit.items() if a and b)
    diff = [(ey[k]['latency_samples'] - ex[k]['latency_samples']) / SAMPLE_RATE for k in both]
    room = [d for d in decisions if d['outcome'] == 'filler' and d.get('filler_kind') == 'room']
    fa_s4 = sum(d['outcome'] != 'hit' for d in s4_decisions)
    fa_pb = sum(d['outcome'] != 'hit' for d in decisions) - len(room)
    return {'positives': len(ex), 'hits_stage4': sum(a for a, _ in hit.values()),
            'hits_playback': sum(b for _, b in hit.values()),
            'hit_stage4_missed_playback': s4_only, 'hit_playback_missed_stage4': pb_only,
            'misses_mcnemar_exact_p': mcnemar_exact(len(s4_only), len(pb_only)),
            'false_activations': {'stage4': fa_s4, 'playback_stream': fa_pb, 'playback_room': len(room),
                                  'exact_conditional_p': mcnemar_exact(fa_s4, fa_pb)},
            'latency_playback_minus_stage4_s': None if not diff else {
                'events_hit_by_both': len(diff), 'identical': sum(v == 0 for v in diff),
                'median': float(np.median(diff)), 'min': float(min(diff)), 'max': float(max(diff))}}


# --- the capture process -------------------------------------------------------

def capture_command(a, meta_path):
    cmd = [str(a.capture_bin), '--source', a.source, '--meta', str(meta_path), '--queue', str(a.queue),
           '--period', str(a.period), '--buffer', str(a.buffer)]
    if a.source == 'alsa':
        cmd += ['--device', a.device]
    else:
        cmd += ['--wav', a.wav]
    if a.seconds:
        cmd += ['--seconds', str(a.seconds)]
    return cmd


def pipe_capacity(fd):
    try:
        return fcntl.fcntl(fd, F_GETPIPE_SZ)
    except OSError:
        return None


def set_pipe_capacity(fd, nbytes):
    """Linux: grows a pipe so a burst's frames fit without blocking the
    writer. Returns what the kernel granted (a power-of-two number of pages,
    capped by /proc/sys/fs/pipe-max-size for unprivileged processes)."""
    try:
        fcntl.fcntl(fd, F_SETPIPE_SZ, nbytes)
    except OSError:
        pass
    return pipe_capacity(fd)


def proc_cpus(pid):
    with open(f'/proc/{pid}/status') as f:
        for line in f:
            if line.startswith('Cpus_allowed_list:'):
                return parse_cpu_list(line.split(':', 1)[1].strip())
    return None


def mixer_state(card):
    try:
        return subprocess.run(['amixer', '-c', str(card), 'scontents'], capture_output=True, text=True,
                              timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f'unavailable: {e}'


def warm_up(front, backend, calls):
    """Discarded inference calls on seeded noise features, the same in a live
    run, its offline recomputation, and Stage 6's W trials; returns the
    features."""
    noise = np.random.RandomState(WARMUP_SEED).randint(-3000, 3000, WINDOW).astype(np.int16)
    x = front.features(waveform(noise))
    for _ in range(calls):
        backend.infer(x)
    return x


class Pipeline:
    """Stage 4's per-window work on live frames: ring buffer, x / max(x),
    MFCC, synchronous inference, float64 softmax, the frozen detector."""

    def __init__(self, front, backend, params):
        self.front, self.backend = front, backend
        self.detector = detector_from(params)
        self.ring = RingBuffer(RING_CAPACITY)
        self.prev_end = None

    def window(self, end):
        t0 = time.perf_counter_ns()
        x = self.ring.latest(WINDOW)
        t1 = time.perf_counter_ns()
        peak = int(x.max())
        logits, probs = None, None
        if peak > 0:
            wav = waveform(x)
            t2 = time.perf_counter_ns()
            feats = self.front.features(wav)
            t3 = time.perf_counter_ns()
            logits = np.asarray(self.backend.infer(feats), np.float32).reshape(-1)
            t4 = time.perf_counter_ns()
            probs = softmax(logits)
        else:
            t2 = t3 = t4 = time.perf_counter_ns()
        score, cls, state, fire = detector_step(self.detector, self.prev_end, end, probs)
        t5 = time.perf_counter_ns()
        t_decision = time.monotonic_ns()
        self.prev_end = end
        return {'end_sample': end, 'peak': peak, 'logits': None if logits is None else logits.tolist(),
                'score': score, 'class': cls, 'state': state, 'decision': fire,
                'ring_us': (t1 - t0) / 1000, 'preprocess_us': (t2 - t1) / 1000, 'mfcc_us': (t3 - t2) / 1000,
                'inference_us': (t4 - t3) / 1000, 'postprocess_us': (t5 - t4) / 1000,
                'total_us': (t5 - t0) / 1000, 't_decision_ns': t_decision,
                'stage_bounds_ns': [t0, t1, t2, t3, t4, t5]}     # Stage 8: the instants behind the *_us


def capture_loop(proc, out, pipeline=None, save_pcm=None, burst_ms=0):
    """Reads the capture stream to its end. Per frame: one row (no audio);
    with a pipeline, every window that becomes due on the capture clock is
    evaluated as soon as its last frame has been read: on arrival, or, with
    burst_ms (Stage 6), at the next burst drain. Either way records are
    handled one at a time in capture order (push, then the windows that frame
    completes), so a window's samples do not depend on the burst setting."""
    if burst_ms:
        os.set_blocking(proc.stdout.fileno(), False)
        stream = burst_records(proc.stdout.fileno(), int(burst_ms * 1_000_000))
    else:
        stream = records(proc.stdout)
    frames_f = open(out / FRAMES, 'w')
    windows_f = open(out / WINDOWS, 'w') if pipeline else None
    pcm = None
    if save_pcm:
        pcm = wave.open(str(save_pcm), 'wb')
        pcm.setnchannels(1)
        pcm.setsampwidth(2)
        pcm.setframerate(SAMPLE_RATE)
    events, expect, segment_start, n_windows, n_frames = [], 0, 0, 0, 0
    try:
        for r, samples in stream:
            r.setdefault('t_read_ns', time.monotonic_ns())   # burst drains stamp their own
            if r['type'] == 'event':
                events.append(r)
                continue
            end = r['index'] + FRAME
            if r['index'] != expect:
                segment_start = r['index']          # announced loss: windows restart after it
            if pipeline:                            # the window first; bookkeeping after its decision
                pipeline.ring.push(samples)
                for e in due_windows(segment_start, expect, end):
                    if e != end:
                        raise SystemExit(f'FAIL: window {e} due at frame end {end}')
                    w = pipeline.window(e)
                    t_cap = capture_instant_ns(r, e)
                    w.update({'window': n_windows, 't_acquire_ns': r['t_acquire_ns'],
                              'acq_to_decision_us': (w['t_decision_ns'] - r['t_acquire_ns']) / 1000,
                              't_capture_ns': t_cap, 'sample_to_decision_us':
                                  None if t_cap is None else (w['t_decision_ns'] - t_cap) / 1000,
                              'burst': r.get('burst'), 'queue_depth': r['depth'], 'backlog': r['backlog'],
                              'cpufreq_khz': cpufreq_khz()})
                    windows_f.write(json.dumps(w) + '\n')
                    n_windows += 1
            r['level_dbfs'] = level_dbfs(samples)
            r['peak_abs'] = int(np.abs(samples.astype(np.int32)).max())
            frames_f.write(json.dumps(r) + '\n')
            n_frames += 1
            if pcm:
                pcm.writeframes(samples.tobytes())
            expect = end
    finally:
        frames_f.close()
        if windows_f:
            windows_f.close()
        if pcm:
            pcm.close()
    (out / EVENTS).write_text(''.join(json.dumps(e) + '\n' for e in events))
    return n_frames, n_windows, events


def epoch_offset(n=EPOCH_OFFSET_SAMPLES, wall=time.time_ns, mono=time.monotonic_ns):
    """Stage 8 (#3): the declared mapping from CLOCK_MONOTONIC to Unix-epoch ns,
    offset = wall - monotonic. Each sample brackets one wall read between two
    monotonic reads; its offset is taken at the bracket's midpoint and half the
    bracket is its uncertainty. The tightest sample is the estimate. Used only to
    give OTLP spans epoch times; never used in any analysis here."""
    samples = []
    for _ in range(n):
        m0 = mono()
        w = wall()
        m1 = mono()
        samples.append({'offset_ns': w - (m0 + m1) // 2, 'uncertainty_ns': (m1 - m0 + 1) // 2})
    best = min(samples, key=lambda x: x['uncertainty_ns'])
    return {'offset_ns': best['offset_ns'], 'uncertainty_ns': best['uncertainty_ns'], 'samples': samples}


def run(a):
    requested, allowed = pin(a)
    clock = time.get_clock_info('monotonic')
    if 'CLOCK_MONOTONIC' not in clock.implementation:
        raise SystemExit(f'FAIL: time.monotonic_ns is {clock.implementation}, not CLOCK_MONOTONIC')
    perf = time.get_clock_info('perf_counter')
    if a.mode == 'run' and perf.implementation != clock.implementation:
        # only --mode run has a pipeline: its stage_bounds_ns (perf_counter_ns) and t_decision_ns
        # (monotonic_ns) must be one clock (Stage 8); a soak never reads perf_counter
        raise SystemExit(f'FAIL: time.perf_counter_ns is {perf.implementation}, not {clock.implementation}')
    stream = None
    if a.source == 'wav' and a.stream:
        stream = json.loads(STREAMS_JSON.read_text())['streams'][a.stream]
        if sha(a.wav) != stream['wav_sha256']:
            raise SystemExit(f'FAIL: {a.wav} does not match the {a.stream} stream SHA256')
    params, pipeline, backend = None, None, None
    if a.mode == 'run':
        if sha(PARAMS) != STAGE4_PARAMS_SHA256:
            raise SystemExit('FAIL: the detection parameters are not the frozen Stage 4 file')
        params = json.loads(PARAMS.read_text())['parameters']
        if (params['window_samples'], params['hop_samples']) != (WINDOW, HOP):
            raise SystemExit('FAIL: the frozen parameters were tuned for another window or hop')
        front = MfccFrontEnd()
        backend = OrtBackend(a.model) if a.backend == 'ort' else RknnBackend(a.model, a.core_mask)
        warm_up(front, backend, a.warmup)         # discarded, before capture starts
        pipeline = Pipeline(front, backend, params)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mixer = mixer_state(a.mixer_card) if a.source == 'alsa' else None
    load_pre, freq_pre, start = loadavg(), cpufreq_snapshot(), datetime.now(timezone.utc).isoformat()
    res_pre = residency_snapshot(pids=[os.getpid()])     # after warm-up, before capture starts
    proc = subprocess.Popen(capture_command(a, out / CAPTURE_META), stdout=subprocess.PIPE, bufsize=0)
    child_cpus = proc_cpus(proc.pid)
    offset_start = epoch_offset()
    t_start = time.monotonic_ns()
    try:
        pipe_bytes = pipe_capacity(proc.stdout.fileno())
        if a.burst_ms:
            pipe_bytes = set_pipe_capacity(proc.stdout.fileno(), BURST_PIPE_BYTES)
            need = 2 * -(-int(a.burst_ms * SAMPLE_RATE / 1000) // FRAME) * FRAME_RECORD_BYTES
            if pipe_bytes is None or pipe_bytes < need:
                raise SystemExit(f'FAIL: pipe capacity {pipe_bytes} B < {need} B (two bursts of frames)')
        n_frames, n_windows, events = capture_loop(proc, out, pipeline, out / PCM if a.save_pcm else None,
                                                   a.burst_ms)
        res_post = residency_snapshot(pids=[os.getpid()])    # before the backend's threads go away
    finally:
        if backend:
            backend.close()
        if proc.poll() is None:
            proc.terminate()
        code = proc.wait()
    t_end = time.monotonic_ns()
    offset_end = epoch_offset()
    if code:
        raise SystemExit(f'FAIL: ea_capture exited {code}; see {out / CAPTURE_META}')
    capture_meta = json.loads((out / CAPTURE_META).read_text())
    meta = {'utc_start': start, 'utc_end': datetime.now(timezone.utc).isoformat(), 'mode': a.mode,
            'source': a.source, 'device': a.device if a.source == 'alsa' else None,
            'wav_file': a.wav, 'wav_sha256': sha(a.wav) if a.wav else None, 'stream': a.stream,
            'stream_wav_sha256': stream['wav_sha256'] if stream else None,
            'frames': n_frames, 'windows': n_windows, 'events': len(events),
            'monotonic_span_ns': [t_start, t_end],
            'frames_sha256': sha(out / FRAMES), 'events_sha256': sha(out / EVENTS),
            'windows_sha256': sha(out / WINDOWS) if pipeline else None,
            'capture_pcm': str(out / PCM) if a.save_pcm else None,
            'capture_pcm_sha256': sha(out / PCM) if a.save_pcm else None,
            'capture_meta': capture_meta, 'capture_command': capture_command(a, out / CAPTURE_META),
            'capture_binary_sha256': sha(a.capture_bin),
            'capture_provenance': json.loads(CAPTURE_PROVENANCE.read_text()) if CAPTURE_PROVENANCE.exists() else None,
            'capture_cpus_allowed': child_cpus, 'mixer_scontents': mixer,
            'burst_ms': a.burst_ms, 'pipe_capacity_bytes': pipe_bytes, 'core_mask': a.core_mask,
            'residency_pre': res_pre, 'residency_post': res_post,
            'residency_delta': residency_delta(res_pre, res_post),
            'window_samples': WINDOW, 'hop_samples': HOP, 'frame_samples': FRAME, 'ring_capacity': RING_CAPACITY,
            'warmup_calls': a.warmup if pipeline else 0,
            'stage_bounds': {'field': 'windows.jsonl stage_bounds_ns', 'stages': list(STAGES),
                             'clock': 'CLOCK_MONOTONIC (time.perf_counter_ns, asserted at start)',
                             'note': 'len(stages) + 1 instants; stage i spans [i, i + 1]; when a window '
                                     'is silent (peak 0) preprocess, mfcc and inference are skipped '
                                     'and have zero length'} if pipeline else None,
            'epoch_offset': {'definition': 'time.time_ns() - CLOCK_MONOTONIC, ns; a declared mapping for '
                                           'OTLP export (Stage 8), never used in any analysis',
                             'start': offset_start, 'end': offset_end},
            'params_file': str(PARAMS) if params else None, 'params_sha256': sha(PARAMS) if params else None,
            'parameters': params, 'backend': a.backend if pipeline else None,
            'runtime': getattr(backend, 'runtime', None), 'runtime_version': getattr(backend, 'runtime_version', None),
            'runtime_library': getattr(backend, 'runtime_library', None),
            'model_file': a.model if pipeline else None, 'model_sha256': sha(a.model) if pipeline else None,
            'feature_extractor': {'module': 'mfcc.py', 'sha256': sha(MFCC_SOURCE)} if pipeline else None,
            'cpus_requested': requested, 'cpus_allowed': allowed,
            'thread_env': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
            'cpufreq_pre': freq_pre, 'cpufreq_post': cpufreq_snapshot(),
            'monotonic_clock': {'implementation': clock.implementation, 'resolution': clock.resolution},
            'timestamp_domains': {
                'capture_sample_clock': 'frame index, window end_sample, gaps: edge-audio first_sample_index '
                                        '(samples since stream start, advanced across announced loss)',
                'host_monotonic_clock': 't_acquire_ns, t_hw_ns, t_pop_ns, t_read_ns, t_decision_ns: '
                                        'CLOCK_MONOTONIC on this machine',
                'stage_times': '*_us: perf_counter_ns durations of one window, never added to the above'},
            'latency': 'acq_to_decision_us = t_decision_ns - t_acquire_ns(block ending at end_sample)',
            'script_sha256': sha(__file__), 'numpy_version': np.__version__, **git_provenance(),
            'container_image': os.environ.get('CONTAINER_IMAGE'),
            'resolved_packages': resolved_packages(), 'host': host_provenance(),
            'loadavg_pre': load_pre, 'loadavg_post': loadavg(),
            'memory_footprint': memory_footprint([a.model] if pipeline else [])}  # once, after the run
    (out / RUN).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({k: meta[k] for k in ('mode', 'source', 'frames', 'windows', 'events', 'cpus_allowed',
                                           'capture_cpus_allowed')}, indent=2))
    print(json.dumps(capture_meta['counters'], indent=2))


# --- analysis -------------------------------------------------------------------

def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_live(d):
    d = Path(d)
    meta = json.loads((d / RUN).read_text())
    for name, key in ((FRAMES, 'frames_sha256'), (EVENTS, 'events_sha256'), (WINDOWS, 'windows_sha256')):
        if meta.get(key) and sha(d / name) != meta[key]:
            raise SystemExit(f'FAIL: {d / name} does not match its run record')
    frames, events = jsonl(d / FRAMES), jsonl(d / EVENTS)
    windows = jsonl(d / WINDOWS) if meta.get('windows_sha256') else []
    return meta, frames, events, windows


def capture_summary(meta, frames, events):
    """Integrity, cadence, clock mapping, and level of one capture."""
    acct = loss_accounting(frames, events)
    t_acq = np.array([f['t_acquire_ns'] for f in frames], np.int64)
    ends = np.array([f['index'] + FRAME for f in frames], np.int64)
    alsa = meta['source'] == 'alsa'
    hw = [(f['hw_pos'], f['t_hw_ns']) for f in frames if f['t_hw_ns']]
    zero_backlog = [f for f in frames if f['backlog'] == 0 and f['t_hw_ns']]
    levels = np.array([f['level_dbfs'] for f in frames], np.float64)
    finite = levels[np.isfinite(levels)]
    duration_s = acct['capture_clock_end'] / SAMPLE_RATE
    wall_s = (t_acq[-1] - t_acq[0]) / 1e9 if len(t_acq) > 1 else None
    return {
        'source': meta['source'], 'capture_counters': meta['capture_meta']['counters'],
        'stop_reason': meta['capture_meta']['stop_reason'], 'adapter_fault': meta['capture_meta']['adapter_fault'],
        'loss_accounting': acct, 'capture_seconds': duration_s,
        'cadence': {'block_interval_us': distribution_us(np.diff(t_acq) / 1e3) if len(t_acq) > 1 else None,
                    'sample_clock_s_per_monotonic_s': (ends[-1] - ends[0]) / SAMPLE_RATE / wall_s if wall_s else None},
        'clock_fit_acquire': clock_fit(ends, t_acq),
        'clock_fit_driver': clock_fit(*zip(*hw)) if alsa and len(hw) > 1 else None,
        'driver_to_user_us': distribution_us([(f['t_acquire_ns'] - f['t_hw_ns']) / 1e3 for f in zero_backlog]),
        'frames_with_backlog': sum(f['backlog'] > 0 for f in frames),
        'backlog_samples_max': max((f['backlog'] for f in frames), default=0),
        'pop_minus_acquire_us': distribution_us([(f['t_pop_ns'] - f['t_acquire_ns']) / 1e3 for f in frames]),
        'read_minus_acquire_us': distribution_us([(f['t_read_ns'] - f['t_acquire_ns']) / 1e3 for f in frames]),
        'queue_depth_max_frames': max((f['depth'] for f in frames), default=0),
        'flags': {'clipped': sum(f['clipped'] for f in frames), 'silent': sum(f['silent'] for f in frames)},
        'level_dbfs': None if not len(finite) else {
            'median': float(np.median(finite)), 'p5': float(np.percentile(finite, 5)),
            'p95': float(np.percentile(finite, 95)), 'p99_9': float(np.percentile(finite, 99.9)),
            'max': float(finite.max()), 'frames_above_median_plus_20db': int(np.sum(finite > np.median(finite) + 20)),
            'digital_zero_frames': int(np.sum(~np.isfinite(levels)))},
        'peak_abs_max': max((f['peak_abs'] for f in frames), default=0),
        'provenance': {k: meta.get(k) for k in (
            'utc_start', 'utc_end', 'git_commit', 'git_dirty', 'script_sha256', 'capture_binary_sha256',
            'cpus_requested', 'cpus_allowed', 'capture_cpus_allowed', 'loadavg_pre', 'loadavg_post',
            'cpufreq_pre', 'cpufreq_post', 'capture_pcm_sha256', 'wav_sha256')},
        'capture_configuration': {k: meta['capture_meta'].get(k) for k in (
            'edge_audio_version', 'edge_audio_commit', 'alsa_lib_version', 'device', 'stream', 'alsa',
            'cpus_allowed', 'sched_policy')}}


def burst_summary(windows):
    """Stage 6: how evaluated windows group into burst drains; None for a run
    without --burst-ms."""
    bursts = [w['burst'] for w in windows if w.get('burst') is not None]
    if not bursts:
        return None
    sizes = np.unique(bursts, return_counts=True)[1]
    return {'bursts': int(len(sizes)), 'windows_per_burst': {
        'median': float(np.median(sizes)), 'min': int(sizes.min()), 'max': int(sizes.max())}}


def pipeline_summary(frames, windows, params):
    """Window schedule, online = offline, decisions, and the latency distributions."""
    acct = loss_accounting(frames, [])
    seg, expect, due = 0, 0, []
    for f in frames:
        if f['index'] != expect:
            seg = f['index']
        due += due_windows(seg, expect, f['index'] + FRAME)
        expect = f['index'] + FRAME
    ends = [w['end_sample'] for w in windows]
    probs = [None if w['logits'] is None else softmax(np.asarray(w['logits'], np.float32)) for w in windows]
    steps = replay(ends, probs, params)
    online = [(w['end_sample'], w['class']) for w in windows if w['decision']]
    offline = [(e, s[1]) for e, s in zip(ends, steps) if s[3]]
    score_diff = [abs(s[0] - w['score']) for s, w in zip(steps, windows) if s[0] is not None and w['score'] is not None]
    scored = [w for w in windows if w['logits'] is not None]
    return {'windows': len(windows), 'schedule_matches_capture_clock': ends == due,
            'undefined_windows': sum(w['state'] == 'undefined' for w in windows),
            'online_vs_offline': {'states_equal': [w['state'] for w in windows] == [s[2] for s in steps],
                                  'decisions_equal': online == offline,
                                  'score_max_abs_difference': max(score_diff, default=0.0)},
            'decisions': [{'end_sample': w['end_sample'], 'class': w['class'], 'score': w['score'],
                           'acq_to_decision_us': w['acq_to_decision_us']} for w in windows if w['decision']],
            'max_keyword_score': max((w['score'] for w in windows if w['score'] is not None), default=None),
            'acq_to_decision_us': distribution_us([w['acq_to_decision_us'] for w in windows]),
            'acq_to_decision_us_decisions': distribution_us(
                [w['acq_to_decision_us'] for w in windows if w['decision']]),
            'sample_to_decision_us': distribution_us([w['sample_to_decision_us'] for w in windows
                                                      if w.get('sample_to_decision_us') is not None]),
            'bursts': burst_summary(windows),
            'acq_to_decision_us_by_a72_khz': by_frequency(windows),
            'total_us_by_a72_khz': by_frequency(windows, key='total_us'),
            'windows_over_one_hop': sum(w['acq_to_decision_us'] > HOP / SAMPLE_RATE * 1e6 for w in windows),
            'over_hop_episodes_post_hoc': over_hop_episodes(
                windows, {f['index'] + FRAME: f['t_read_ns'] for f in frames}),
            'queue_depth_max_frames': max((w['queue_depth'] for w in windows), default=0),
            'stages_us': {k: percentiles([w[k] for w in scored]) for k in TIMED if k != 'read_us'} if scored else None,
            'loss': acct['lost_samples']}


def compare_with_stage4(windows, stage4_dir, frames, segments, params):
    """Digital injection vs Stage 4's board run on the same stream: the
    schedule, the logits, the decisions, and, per hit, the onset -> decision
    latency on the host monotonic clock against Stage 4's on the sample clock."""
    from stream_eval import load_run
    smeta, srows, sprobs = load_run(stage4_dir)
    s_ends = [r['end_sample'] for r in srows]
    ends = [w['end_sample'] for w in windows]
    lx = np.array([w['logits'] if w['logits'] is not None else [np.nan] * 12 for w in windows], np.float64)
    ly = np.array([r['logits'] if r['logits'] is not None else [np.nan] * 12 for r in srows], np.float64)
    same_schedule = ends == s_ends
    dx = [(w['end_sample'], w['class']) for w in windows if w['decision']]
    dy = [(r['end_sample'], r['class']) for r in srows if r['decision']]
    out = {'stage4_dir': str(stage4_dir), 'stage4_model_sha256': smeta['model_sha256'],
           'schedule_identical': same_schedule,
           'logits_bit_identical': bool(same_schedule and np.array_equal(lx, ly, equal_nan=True)),
           'logits_max_abs_difference': float(np.nanmax(np.abs(lx - ly))) if same_schedule else None,
           'decisions_identical': dx == dy, 'decisions': len(dx), 'stage4_decisions': len(dy)}
    decisions = [(w['end_sample'], w['class'], w['score']) for w in windows if w['decision']]
    events, scored = ledger(decisions, segments)
    acquire = {f['index'] + FRAME: f['t_acquire_ns'] for f in frames}
    t_dec = {w['end_sample']: w['t_decision_ns'] for w in windows}
    diff, mono, quant = [], [], []
    for e in events:
        if e['kind'] != 'positive' or e['decision_end'] is None:
            continue
        block_end = (e['onset'] // FRAME + 1) * FRAME        # the block holding the onset sample
        lat_m = (t_dec[e['decision_end']] - acquire[block_end]) / 1e9
        lat_s = e['latency_samples'] / SAMPLE_RATE
        mono.append(lat_m)
        diff.append(lat_m - lat_s)
        quant.append((block_end - e['onset']) / SAMPLE_RATE)
    out['ledger'] = score_ledger(events, scored, len(frames) * FRAME / SAMPLE_RATE, params['refractory_samples'])
    out['onset_to_decision_monotonic_s'] = latency_summary([v * SAMPLE_RATE for v in mono])
    out['monotonic_minus_sample_clock_latency_s'] = None if not diff else {
        'n': len(diff), 'median': float(np.median(diff)), 'p95': float(np.percentile(diff, 95)),
        'min': float(min(diff)), 'max': float(max(diff)),
        'onset_block_quantization_s': {'min': float(min(quant)), 'max': float(max(quant))}}
    return out


def analyze(a):
    params = json.loads(PARAMS.read_text())['parameters']
    result = {'params_sha256': sha(PARAMS), 'parameters': params}
    if a.soak:
        meta, frames, events, _ = load_live(a.soak)
        result['soak'] = capture_summary(meta, frames, events)
    if a.ambient:
        meta, frames, events, windows = load_live(a.ambient)
        cap = capture_summary(meta, frames, events)
        pipe = pipeline_summary(frames, windows, params)
        result['ambient'] = {**cap, 'pipeline': pipe,
                             'false_activations': rate_per_hour(len(pipe['decisions']), cap['capture_seconds'])}
    inject, inject_windows = [], []
    for d in a.inject:
        meta, frames, events, windows = load_live(d)
        streams = json.loads(STREAMS_JSON.read_text())
        if meta['stream_wav_sha256'] != streams['streams']['eval']['wav_sha256']:
            raise SystemExit(f'FAIL: {d} is not the Stage 4 evaluation stream')
        if sha(segments_csv('eval')) != streams['streams']['eval']['segments_csv_sha256']:
            raise SystemExit('FAIL: the evaluation manifest differs from streams.json')
        if meta['model_sha256'] != STAGE2['fp16_logits_rknn_sha256'] or meta['params_sha256'] != STAGE4_PARAMS_SHA256:
            raise SystemExit(f'FAIL: {d} is not the Stage 4 board model / frozen parameters')
        entry = {'dir': str(d), **capture_summary(meta, frames, events),
                 'pipeline': pipeline_summary(frames, windows, params),
                 'expected_windows': len(window_ends(streams['streams']['eval']['samples']))}
        if a.stage4:
            entry['vs_stage4'] = compare_with_stage4(windows, a.stage4, frames, read_segments('eval'), params)
        inject.append(entry)
        inject_windows.append(windows)
    if inject:
        result['inject'] = inject
        if len(inject) > 1:
            w = inject_windows
            result['inject_determinism'] = {
                'decisions_identical': [(x['end_sample'], x['class']) for x in w[0] if x['decision']]
                == [(x['end_sample'], x['class']) for x in w[1] if x['decision']],
                'logits_bit_identical': [x['logits'] for x in w[0]] == [x['logits'] for x in w[1]]}
    if a.playback:
        meta, frames, events, windows = load_live(a.playback)
        cap = capture_summary(meta, frames, events)
        with wave.open(str(Path(a.playback) / PCM)) as w:
            captured = np.frombuffer(w.readframes(w.getnframes()), '<i2')
        with wave.open(str(a.reference)) as w:
            reference = np.frombuffer(w.readframes(w.getnframes()), '<i2')
        if cap['loss_accounting']['lost_samples']:
            raise SystemExit('FAIL: the playback capture lost samples; the saved PCM is not on one clock')
        al = align_playback(reference, captured)
        accepted = alignment_accepted(al)
        segs = map_segments(read_segments('eval'), al['offset_samples'], al['ratio'], len(captured))
        decisions = [(w['end_sample'], w['class'], w['score']) for w in windows if w['decision']]
        events_, scored = ledger(decisions, segs)
        pb = {**cap, 'alignment': {**al, 'accepted': accepted, 'rule': {
                  'min_score': ALIGN_MIN_SCORE, 'max_abs_drift_ppm': ALIGN_MAX_DRIFT_PPM},
                  'offset_mod_hop_samples': al['offset_samples'] % HOP},
              'delivered_vs_reference_at_offset': exactness(reference, captured, al['offset_samples']),
              'pipeline': pipeline_summary(frames, windows, params),
              'ledger': score_ledger(events_, scored, len(reference) / SAMPLE_RATE, params['refractory_samples']),
              'ledger_descriptive_only': not accepted, 'events': events_, 'decisions': scored}
        if accepted and a.stage4:
            from stream_eval import load_run
            _, srows, _ = load_run(a.stage4)
            s4_events, s4_scored = ledger([(r['end_sample'], r['class'], r['score']) for r in srows if r['decision']],
                                          read_segments('eval'))
            pb['vs_stage4'] = compare_playback(events_, scored, s4_events, s4_scored)
        elif not accepted:
            pb['vs_stage4'] = 'declared failed: alignment rejected by the registered rule'
        result['playback'] = pb
    Path(a.out).write_text(json.dumps(result, indent=2, default=float) + '\n')
    brief = {}
    for k in ('soak', 'ambient'):
        if k in result:
            r = result[k]
            brief[k] = {'clean': r['loss_accounting']['clean'], 'seconds': r['capture_seconds'],
                        'clock_fit_driver': r['clock_fit_driver'], 'level_dbfs': r['level_dbfs']}
            if 'pipeline' in r:
                brief[k].update({'decisions': r['pipeline']['decisions'],
                                 'acq_to_decision_us': r['pipeline']['acq_to_decision_us']})
    for r in result.get('inject', []):
        brief.setdefault('inject', []).append({'clean': r['loss_accounting']['clean'],
                                               'acq_to_decision_us': r['pipeline']['acq_to_decision_us'],
                                               'vs_stage4': {k: v for k, v in r.get('vs_stage4', {}).items()
                                                             if k != 'ledger'}})
    if 'playback' in result:
        r = result['playback']
        brief['playback'] = {'clean': r['loss_accounting']['clean'], 'level_dbfs': r['level_dbfs'],
                             'alignment': r['alignment'], 'delivered_vs_reference': r['delivered_vs_reference_at_offset'],
                             'acq_to_decision_us': r['pipeline']['acq_to_decision_us'],
                             'misses': r['ledger']['misses'], 'false_activations': r['ledger']['false_activations'],
                             'latency': r['ledger']['latency_onset_to_decision'], 'vs_stage4': r.get('vs_stage4')}
    print(json.dumps(brief, indent=2, default=float))


def recompute_windows(frames, pcm, pipeline):
    """Every window of a loss-free capture, evaluated continuously: one frame
    at a time from the delivered audio, each window as soon as its last frame
    is pushed (the Stage 4b order, with no capture and no bursts)."""
    rows, expect = [], 0
    for f in frames:
        end = f['index'] + FRAME
        pipeline.ring.push(pcm[f['index']:end])
        rows += [pipeline.window(e) for e in due_windows(0, expect, end)]
        expect = end
    return rows


def compare_windows(online, offline):
    """Online windows of a live run vs their offline recomputation: the
    schedule, the logits bit for bit, the detector states, and the decisions."""
    same = [w['end_sample'] for w in online] == [r['end_sample'] for r in offline]
    differ = [w['end_sample'] for w, r in zip(online, offline) if w['logits'] != r['logits']]
    return {'windows_online': len(online), 'windows_offline': len(offline), 'schedule_identical': same,
            'logits_bit_identical': same and not differ, 'windows_with_different_logits': len(differ),
            'first_different_end_sample': differ[0] if differ else None,
            'states_identical': [w['state'] for w in online] == [r['state'] for r in offline],
            'decisions_identical': [(w['end_sample'], w['class']) for w in online if w['decision']]
            == [(r['end_sample'], r['class']) for r in offline if r['decision']],
            'decisions': sum(bool(w['decision']) for w in online)}


def recompute(a):
    """Stage 6 invariance check for one saved run (--run): the same model,
    warm-up, and frozen detector, evaluated offline over the run's saved
    audio. Bursting and the ALSA period may move when a window is
    evaluated, never what it computes; this shows it end to end. The run
    must be loss-free, so its saved PCM and the capture clock coincide."""
    requested, allowed = pin(a)
    d = Path(a.run)
    meta, frames, events, windows = load_live(d)
    if not loss_accounting(frames, events)['clean']:
        raise SystemExit(f'FAIL: {d} is not loss-free; its saved audio is not on the capture clock')
    if not meta.get('capture_pcm_sha256') or sha(d / PCM) != meta['capture_pcm_sha256']:
        raise SystemExit(f'FAIL: {d / PCM} is missing or is not the run\'s saved audio')
    if sha(meta['model_file']) != meta['model_sha256']:
        raise SystemExit('FAIL: the model file differs from the one the run used')
    with wave.open(str(d / PCM)) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), '<i2')
    if len(pcm) != len(frames) * FRAME:
        raise SystemExit('FAIL: the saved audio does not hold exactly the delivered frames')
    front = MfccFrontEnd()
    backend = (RknnBackend(meta['model_file'], meta.get('core_mask') or a.core_mask) if meta['backend'] == 'rknn'
               else OrtBackend(meta['model_file']))
    t0 = time.monotonic_ns()
    try:
        warm_up(front, backend, meta['warmup_calls'])
        offline = recompute_windows(frames, pcm, Pipeline(front, backend, meta['parameters']))
    finally:
        backend.close()
    result = {'run': str(d), 'run_burst_ms': meta.get('burst_ms'),
              'run_alsa_period': (meta['capture_meta'].get('alsa') or {}).get('period_size'),
              'model_sha256': meta['model_sha256'], 'capture_pcm_sha256': meta['capture_pcm_sha256'],
              'runtime_library': getattr(backend, 'runtime_library', None),
              **compare_windows(windows, offline),
              'recompute_seconds': (time.monotonic_ns() - t0) / 1e9, 'cpus_requested': requested,
              'cpus_allowed': allowed, 'script_sha256': sha(__file__), **git_provenance(),
              'utc': datetime.now(timezone.utc).isoformat()}
    Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('run', 'windows_online', 'logits_bit_identical',
                                             'decisions_identical', 'decisions')}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['soak', 'run', 'analyze', 'recompute'])
    p.add_argument('--source', choices=['alsa', 'wav'], default='alsa')
    p.add_argument('--device', default=ES8388_PCM, help='ALSA capture PCM, by card ID')
    p.add_argument('--wav', help='--source wav: the WAV released in real time')
    p.add_argument('--stream', choices=['dev', 'eval'], help='--source wav: verify the WAV is this Stage 4 stream')
    p.add_argument('--seconds', type=float, default=0, help='capture duration; 0 = to the end of the WAV')
    p.add_argument('--queue', type=int, default=100, help='edge-audio frame queue capacity (frames of 20 ms)')
    p.add_argument('--period', type=int, default=FRAME, help='ALSA period size request (frames)')
    p.add_argument('--buffer', type=int, default=10 * FRAME, help='ALSA buffer size request (frames)')
    p.add_argument('--burst-ms', type=float, default=0,
                   help='Stage 6: drain the capture pipe every N ms on CLOCK_MONOTONIC (0 = each frame on arrival)')
    p.add_argument('--run', help='recompute: the saved live run dir to evaluate again offline')
    p.add_argument('--capture-bin', default=str(CAPTURE_BIN))
    p.add_argument('--mixer-card', default=ES8388_CARD)
    p.add_argument('--save-pcm', action='store_true', help='keep the delivered audio (board-side, gitignored)')
    p.add_argument('--backend', choices=['ort', 'rknn'])
    p.add_argument('--model')
    p.add_argument('--core-mask', choices=list(RknnBackend.CORE_MASKS), default='0')
    p.add_argument('--cpus', help="set this process's CPU affinity (kernel cpu-list) and verify it")
    p.add_argument('--warmup', type=int, default=WARMUP)
    p.add_argument('--out', help='soak/run: results dir; analyze: JSON report')
    p.add_argument('--soak', help='analyze: soak run dir')
    p.add_argument('--ambient', help='analyze: ambient live run dir')
    p.add_argument('--inject', nargs='*', default=[], help='analyze: digital-injection run dirs')
    p.add_argument('--stage4', help='analyze: the Stage 4 board run dir on the same stream')
    p.add_argument('--playback', help='analyze: played-back reference run dir (operator)')
    p.add_argument('--reference', help='analyze: the reference WAV that was played')
    a = p.parse_args()
    if not a.out:
        p.error('--out is required')
    if a.mode in ('soak', 'run'):
        if a.source == 'wav' and not a.wav:
            p.error('--source wav needs --wav')
        if a.source == 'alsa' and not a.seconds:
            p.error('--source alsa needs --seconds')
    if a.mode == 'run' and not (a.backend and a.model):
        p.error('--mode run needs --backend and --model')
    if a.mode == 'analyze' and a.playback and not a.reference:
        p.error('--playback needs --reference')
    if a.mode == 'recompute' and not a.run:
        p.error('--mode recompute needs --run')
    if a.burst_ms < 0:
        p.error('--burst-ms must be >= 0')
    {'soak': run, 'run': run, 'analyze': analyze, 'recompute': recompute}[a.mode](a)


if __name__ == '__main__':
    main()
