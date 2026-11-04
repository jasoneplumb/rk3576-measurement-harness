#!/usr/bin/env python3
"""KWS Stage 4b addendum (issue #3): is a silent capture channel faithful to
what was played into it? (docs/results-kws-stage4b.md, "Addendum").

A channel is a playback PCM and a capture PCM plus the mixer state that joins
them, e.g. the RK3576 SAI1 digital loopback (playback SDO0 routed into capture
SDI0, no sound). A short probe releases a slice of the reference stream on the
playback PCM while the capture PCM records, then checks the capture against
the slice:

  envelope time scale  RMS envelopes (10 ms) of slice and capture; the slice's
                       envelope is resampled by s and slid along the
                       capture's; the s with the best Pearson correlation,
                       on a 0.005 grid over [0.5, 2], refined to 0.0005.
                       s > 1: the capture plays the slice faster (time-
                       compressed); a faithful channel gives s = 1.
  window correlation   the lag of the whole slice in the capture (normalized
                       FFT cross-correlation), then the Pearson correlation of
                       every non-silent 0.1 s window of the slice with the
                       capture at that one lag. A time-scale error drifts the
                       windows off the lag; over a 5 s slice even 2e-5 does.
  bit exactness        the fraction of samples identical at that lag, the
                       first differing sample, and the largest difference.

The played file is the slice followed by PAD_S of digital silence: stopping a
playback loses its last few milliseconds before they reach the serializer
(observed: 72 samples), and the pad is what is lost instead.

faithful = |s - 1| <= SCALE_TOLERANCE and every non-silent window >= 0.9,
and (probe) neither arecord nor aplay reported an xrun: an overrun or
underrun breaks the capture's sample clock, so the checks above no longer
describe the channel.

  --mode probe   on the board: arecord + aplay on raw hw: PCMs (no plug, no
                 resampling), then the checks per captured channel; one JSON.
  --mode check   the checks on an existing capture WAV.
  --mode level   capture only: per-channel RMS, peak, and non-zero fraction.
                 --require-signal fails on digital zero (all channels), the
                 signature of a capture input latched to an idle loopback.
"""
import argparse
import json
import subprocess
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import git_provenance, sha
from live_eval import exactness, mixer_state, xcorr_lag

ENVELOPE_HOP_S = 0.010
SCALES = np.round(np.arange(0.5, 2.0 + 1e-9, 0.005), 3)
FINE_STEP = 0.0005
SCALE_TOLERANCE = 0.005                      # one step of the coarse grid
PAD_S = 0.25
CAPTURE_BUFFER_US = 2_000_000                # arecord writes its WAV in the reading thread: absorb I/O stalls
WINDOW_S = 0.1
WINDOW_MIN_CORRELATION = 0.9
# ALSA cards by card ID, never by number: enumeration order changes per boot (#81).
ES8388_CARD, XVF3800_CARD = 'rockchipes8388', 'Array'
ES8388_PCM = f'hw:CARD={ES8388_CARD},DEV=0'
SILENT_DBFS = -60.0                          # edge-audio's silence threshold (frame RMS)


# --- checks (pure) -----------------------------------------------------------

def rms_envelope(x, hop):
    """RMS of consecutive non-overlapping blocks of hop samples."""
    x = np.asarray(x, np.float64)
    n = len(x) // hop
    return np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1))


def pearson_lags(r, c):
    """Pearson correlation of r with every len(r)-long window of c (direct;
    for envelopes, a few thousand points)."""
    r, c = np.asarray(r, np.float64), np.asarray(c, np.float64)
    n, m = len(r), len(c) - len(r) + 1
    if m < 1:
        return np.array([])
    r = r - r.mean()
    s1 = np.concatenate([[0.0], np.cumsum(c)])
    s2 = np.concatenate([[0.0], np.cumsum(c * c)])
    var = (s2[n:n + m] - s2[:m]) - (s1[n:n + m] - s1[:m]) ** 2 / n
    num = np.correlate(c, r, 'valid')
    return num / np.sqrt(np.maximum(var, 1e-300) * max(np.dot(r, r), 1e-300))


def envelope_time_scale(reference, captured, rate, scales=SCALES, fine_step=FINE_STEP, hop_s=ENVELOPE_HOP_S):
    """captured(t) ~ g * reference(s * t - c): the scale s (and lag) whose
    resampled reference envelope best matches the capture's, on the grid
    `scales`, then refined in fine_step steps within one grid step of it."""
    hop = int(round(hop_s * rate))
    er, ec = rms_envelope(reference, hop), rms_envelope(captured, hop)

    def search(grid):
        best = None
        for s in grid:
            k = np.arange(int((len(er) - 1) / s) + 1)
            scores = pearson_lags(np.interp(k * s, np.arange(len(er)), er), ec)
            if len(scores) and (best is None or scores.max() > best[2]):
                best = (float(s), int(np.argmax(scores)), float(scores.max()))
        return best

    coarse = search(scales)
    if coarse is None:
        return None
    n = int(round(float(np.min(np.diff(scales))) / fine_step))     # the fine grid holds the coarse best
    best = search(np.round(coarse[0] + fine_step * np.arange(-n, n + 1), 6))
    return {'scale': best[0], 'lag_s': best[1] * hop / rate, 'score': best[2], 'hop_samples': hop,
            'coarse_scale': coarse[0]}


def window_correlations(reference, captured, lag, rate, window_s=WINDOW_S, silent_dbfs=SILENT_DBFS):
    """Pearson correlation of each non-silent window of the reference with the
    capture at one fixed lag; silent reference windows (RMS below
    silent_dbfs) are skipped, as are windows the capture does not cover."""
    ref, cap = np.asarray(reference, np.float64), np.asarray(captured, np.float64)
    win, floor = int(round(window_s * rate)), 32768.0 * 10 ** (silent_dbfs / 20)
    out = []
    for i in range(0, len(ref) - win + 1, win):
        r, c = ref[i:i + win], cap[lag + i:lag + i + win]
        if len(c) < win or np.sqrt(np.mean(r * r)) < floor:
            continue
        r, c = r - r.mean(), c - c.mean()
        den = np.sqrt(np.dot(r, r) * np.dot(c, c))
        out.append(float(np.dot(r, c) / den) if den else 0.0)
    return out


def levels(x):
    """Per channel of an int16 capture ([n] or [n, channels]): RMS in LSB,
    the peak, and the fraction of non-zero samples."""
    x = np.asarray(x)
    x = x.reshape(len(x), -1)
    f = x.astype(np.float64)
    return [{'channel': c, 'rms_lsb': float(np.sqrt(np.mean(f[:, c] ** 2))) if len(x) else 0.0,
             'peak_abs': int(np.abs(f[:, c]).max()) if len(x) else 0,
             'nonzero_fraction': float(np.mean(x[:, c] != 0)) if len(x) else 0.0} for c in range(x.shape[1])]


def xruns(alsa_utility_stderr):
    """The overrun / underrun reports in an arecord or aplay stderr."""
    return [line.strip() for line in alsa_utility_stderr.splitlines()
            if 'overrun' in line.lower() or 'underrun' in line.lower()]


def check(reference, captured, rate):
    """All three checks of one captured channel against the played slice."""
    lag, score = xcorr_lag(reference, captured, len(captured) - len(reference))
    win = window_correlations(reference, captured, lag, rate)
    scale = envelope_time_scale(reference, captured, rate)
    faithful = bool(scale and abs(scale['scale'] - 1) <= SCALE_TOLERANCE + 1e-9 and win
                    and min(win) >= WINDOW_MIN_CORRELATION)
    return {'lag_samples': lag, 'lag_s': lag / rate, 'whole_slice_correlation': score,
            'envelope_time_scale': scale,
            'window_correlation': {'windows': len(win), 'min': min(win, default=None),
                                   'median': float(np.median(win)) if win else None,
                                   'below_threshold': sum(w < WINDOW_MIN_CORRELATION for w in win)},
            'exactness': exactness(reference, captured, lag), 'faithful': faithful}


# --- WAV I/O and the board probe -------------------------------------------

def read_wav(path):
    """int16 WAV -> (rate, samples [n, channels])."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise SystemExit(f'FAIL: {path} is not 16-bit')
        x = np.frombuffer(w.readframes(w.getnframes()), '<i2')
        return w.getframerate(), x.reshape(-1, w.getnchannels())


def write_wav(path, rate, samples):
    x = np.asarray(samples, '<i2')
    x = x.reshape(len(x), -1)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(x.tobytes())


def reference_slice(path, start_s, seconds):
    rate, x = read_wav(path)
    if x.shape[1] != 1:
        raise SystemExit(f'FAIL: {path} is not mono')
    a = int(round(start_s * rate))
    return rate, x[a:a + int(round(seconds * rate)), 0]


def probe(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rate, ref = reference_slice(a.reference, a.start, a.seconds)
    play = out / 'played.wav'
    padded = np.concatenate([ref, np.zeros(int(round(a.pad * rate)), ref.dtype)])
    write_wav(play, rate, np.repeat(padded[:, None], a.play_channels, axis=1))
    cap_path = out / 'capture.wav'
    record_s = int(np.ceil(a.seconds + a.pad + a.lead + a.tail))
    mixers = {c: mixer_state(c) for c in a.mixer_cards}
    rec = subprocess.Popen(['arecord', '-v', '-D', a.capture_device, '-f', 'S16_LE', '-r', str(rate),
                            '-c', str(a.channels), '-B', str(CAPTURE_BUFFER_US), '-d', str(record_s), str(cap_path)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    time.sleep(a.lead)
    t0 = time.monotonic()
    ply = subprocess.run(['aplay', '-v', '-D', a.play_device, str(play)], capture_output=True, text=True)
    play_wall_s = time.monotonic() - t0
    rec_err = rec.communicate()[1]
    if rec.returncode or ply.returncode:
        raise SystemExit(f'FAIL: arecord {rec.returncode} / aplay {ply.returncode}\n{rec_err}\n{ply.stderr}')
    cap_rate, cap = read_wav(cap_path)
    if cap_rate != rate:
        raise SystemExit(f'FAIL: captured at {cap_rate} Hz, expected {rate}')
    xr = {'arecord': xruns(rec_err), 'aplay': xruns(ply.stderr)}
    channels = [{'channel': ch, 'peak_abs': int(np.abs(cap[:, ch].astype(np.int32)).max()),
                 **check(ref, cap[:, ch], rate)} for ch in range(cap.shape[1])]
    if xr['arecord'] or xr['aplay']:
        for c in channels:
            c['faithful'] = False
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'label': a.label, 'xruns': xr,
              'reference': a.reference, 'slice_start_s': a.start, 'slice_seconds': a.seconds, 'pad_s': a.pad,
              'rate': rate,
              'capture_device': a.capture_device, 'capture_channels': a.channels,
              'play_device': a.play_device, 'play_channels': a.play_channels,
              'play_wall_s': play_wall_s, 'played_seconds': len(ref) / rate,
              'arecord_setup': rec_err, 'aplay_setup': ply.stderr, 'mixer_before': mixers,
              'script_sha256': sha(__file__), **git_provenance(), 'channels': channels}
    (out / 'probe.json').write_text(json.dumps(result, indent=2) + '\n')
    print_brief(result)
    return result


def print_brief(result):
    for c in result['channels']:
        s, w, e = c['envelope_time_scale'], c['window_correlation'], c['exactness']
        print(json.dumps({'label': result.get('label'), 'channel': c['channel'], 'peak_abs': c.get('peak_abs'),
                          'faithful': c['faithful'], 'scale': s and s['scale'], 'scale_score': s and s['score'],
                          'lag_s': c['lag_s'], 'window_min': w['min'], 'window_median': w['median'],
                          'identical_fraction': e and e['identical_fraction'],
                          'play_wall_s': result.get('play_wall_s'), 'xruns': result.get('xruns')}))


def level(a):
    out = Path(a.out)
    cap = out.with_suffix('.wav')
    rec = subprocess.run(['arecord', '-q', '-D', a.capture_device, '-f', 'S16_LE', '-r', str(a.rate),
                          '-c', str(a.channels), '-d', str(int(np.ceil(a.seconds))), str(cap)],
                         capture_output=True, text=True)
    if rec.returncode:
        raise SystemExit(f'FAIL: arecord {rec.returncode}\n{rec.stderr}')
    _, x = read_wav(cap)
    result = {'utc': datetime.now(timezone.utc).isoformat(), 'label': a.label, 'capture_device': a.capture_device,
              'channels': levels(x), 'mixer': {c: mixer_state(c) for c in a.mixer_cards},
              'script_sha256': sha(__file__), **git_provenance()}
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'label': a.label, 'channels': result['channels']}))
    if a.require_signal and not any(c['nonzero_fraction'] for c in result['channels']):
        raise SystemExit(f'FAIL: {a.capture_device} delivers digital zero')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['probe', 'check', 'level'])
    p.add_argument('--reference', default='artifacts/kws_stage4/eval_stream.wav')
    p.add_argument('--start', type=float, default=30.0, help='slice start in the reference (s)')
    p.add_argument('--seconds', type=float, default=5.0, help='slice length (s)')
    p.add_argument('--capture-device', default=ES8388_PCM)
    p.add_argument('--play-device', default=ES8388_PCM)
    p.add_argument('--channels', type=int, default=1, help='capture channels')
    p.add_argument('--play-channels', type=int, default=1, help='the slice duplicated onto this many channels')
    p.add_argument('--pad', type=float, default=PAD_S, help='digital silence played after the slice (s)')
    p.add_argument('--lead', type=float, default=0.5, help='capture runs this long before playback starts (s)')
    p.add_argument('--tail', type=float, default=1.5, help='capture runs this long past the slice (s)')
    p.add_argument('--mixer-cards', nargs='*', default=[ES8388_CARD, XVF3800_CARD])
    p.add_argument('--label')
    p.add_argument('--rate', type=int, default=16000, help='level: capture rate')
    p.add_argument('--require-signal', action='store_true', help='level: fail on digital zero')
    p.add_argument('--capture', help='check: the captured WAV')
    p.add_argument('--out', required=True, help='probe: output dir; check, level: JSON report')
    a = p.parse_args()
    if a.mode in ('probe', 'level'):
        {'probe': probe, 'level': level}[a.mode](a)
        return
    if not a.capture:
        p.error('--mode check needs --capture')
    rate, ref = reference_slice(a.reference, a.start, a.seconds)
    cap_rate, cap = read_wav(a.capture)
    if cap_rate != rate:
        raise SystemExit(f'FAIL: capture is {cap_rate} Hz, reference {rate}')
    result = {'label': a.label, 'capture': a.capture, 'reference': a.reference, 'slice_start_s': a.start,
              'slice_seconds': a.seconds, 'rate': rate,
              'channels': [{'channel': ch, **check(ref, cap[:, ch], rate)} for ch in range(cap.shape[1])]}
    Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
    print_brief(result)


if __name__ == '__main__':
    main()
