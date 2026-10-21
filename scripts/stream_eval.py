#!/usr/bin/env python3
"""KWS Stage 4 (issue #3): deterministic-playback streaming pipeline. A
file-fed ring buffer, a sliding one-second window, the Stage 3 front end and
model, and a detection stage (smoothing, threshold, refractory period), run
over a pinned stream concatenated from Speech Commands v2 positives,
negatives, silence, and background noise (docs/results-kws-stage4.md).

One timestamp domain. Detection latency is defined on the STREAM'S SAMPLE
CLOCK only: an event's onset is the stream sample where its clip starts, and
a decision's time is the end sample of the window that produced it (the
first sample at which that window is complete), both / 16 kHz. Playback is
deterministic and unpaced, so sample time is the only domain in which onset
and decision are both defined and reproducible. Host wall-clock stage times
(perf_counter_ns) are recorded per window as well; they are never mixed into
detection latency.

  --mode build    rkbase: from the two TFDS-pinned archives, builds the
                  disjoint development and evaluation streams (seeded
                  speaker / silence / noise splits) into artifacts/kws_stage4/
                  and writes their committed manifests (docs/kws_stage4/).
  --mode run      rkbase (ORT) or board (RKNNLite): the stream through the
                  ring buffer, window by window. Raw per-window rows (window
                  end sample, logits, detector state; stage wall times) only.
  --mode tune     rkbase: the detection-parameter grid on a DEVELOPMENT run;
                  writes the frozen parameters. Refuses an evaluation run.
  --mode analyze  rkbase: the per-event ledger, misses, false activations per
                  hour, the latency distribution, host vs board, determinism,
                  and the wall-clock throughput, all from the raw rows.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
import wave
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import (OrtBackend, RknnBackend, git_provenance, host_provenance, loadavg, percentiles,
                       resolved_packages, sha)
from fp16_output_stage import softmax
from mfcc import SAMPLE_RATE, MfccFrontEnd, waveform
from pipeline_eval import MFCC_SOURCE, STAGE2, cpufreq_snapshot, cpus_allowed, parse_cpu_list
from prepare_kws import LABELS

WINDOW = SAMPLE_RATE                    # the model's one-second input
HOP = 640                               # 40 ms: fixed by design, not tuned
RING_CAPACITY = 2 * WINDOW
KEYWORDS = LABELS[:10]                  # the model's ten target words: positives
SILENCE_LABEL, UNKNOWN_LABEL = LABELS.index('silence'), LABELS.index('unknown')
STREAMS = ('dev', 'eval')
STREAM_SEEDS = {'dev': 5, 'eval': 6}
SPLIT_SEED = 4                          # speaker and silence-clip split between the two streams
POSITIVES_PER_KEYWORD, NEGATIVES = 20, 100
NOISE_SECTION_SAMPLES = (WINDOW, 3 * WINDOW // 2)   # seeded section lengths, inclusive
WARMUP = 30
# the tuning grid and its objective (--mode tune), fixed before the development run
GRID = {'smoothing_windows': (1, 2, 3, 4, 5, 6, 8),
        'threshold': (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99),
        'refractory_s': (0.5, 1.0, 1.5, 2.0)}
OBJECTIVE = ('minimize misses + false activations on the development stream (host fp32); ties: lower '
             'median latency, then higher threshold, then longer refractory, then fewer smoothing windows')

STAGE4 = Path('artifacts/kws_stage4')
MANIFESTS = Path('docs/kws_stage4')     # committed: the streams' segments, hashes, frozen parameters
STREAMS_JSON = MANIFESTS / 'streams.json'
PARAMS = MANIFESTS / 'frozen_parameters.json'
GRID_CSV = MANIFESTS / 'dev_grid.csv'
CLIPS = Path('artifacts/kws_corpus/test_clips.csv')   # kws01: excluded from both streams
ROWS, RUN = 'stream_rows.jsonl', 'stream_run.json'
TIMED = ('read_us', 'ring_us', 'preprocess_us', 'mfcc_us', 'inference_us', 'postprocess_us', 'total_us')
SEGMENT_FIELDS = ('segment', 'kind', 'label', 'label_name', 'source', 'source_start', 'samples',
                  'stream_start', 'stream_end', 'speaker', 'pcm_sha256')
SEGMENT_KINDS = ('positive', 'negative', 'silence', 'noise')
SPEAKER = re.compile(r'([0-9a-f]{8})_nohash_')


def stream_wav(name):
    return STAGE4 / f'{name}_stream.wav'


def segments_csv(name):
    return MANIFESTS / f'{name}_segments.csv'


# --- stream construction (pure) ----------------------------------------------

def speaker_of(path):
    m = SPEAKER.search(os.path.basename(path))
    if not m:
        raise ValueError(f'no speaker id in {path!r}')
    return m.group(1)


def split_half(items, rng):
    """Sorted items, permuted by rng: (first half, second half), each sorted."""
    items = sorted(items)
    perm = [items[i] for i in rng.permutation(len(items))]
    return sorted(perm[:len(items) // 2]), sorted(perm[len(items) // 2:])


def noise_sections(n_samples, rng, lengths=NOISE_SECTION_SAMPLES):
    """Consecutive [start, end) sections covering [0, n_samples): lengths drawn
    from rng.randint(lo, hi + 1); a remainder shorter than lo joins the last."""
    lo, hi = lengths
    if n_samples < lo:
        raise ValueError(f'{n_samples} samples cannot hold one {lo}-sample section')
    out, start = [], 0
    while n_samples - start >= lo:
        end = min(start + int(rng.randint(lo, hi + 1)), n_samples)
        out.append([start, end])
        start = end
    out[-1][1] = n_samples
    return [tuple(s) for s in out]


def layout(words, fillers, rng):
    """Interleave word clips with filler items: gap, word, gap, ..., word, gap.
    Words and fillers are permuted by rng; every gap gets one filler, and each
    remaining filler joins a gap drawn by rng. Items are dicts with 'samples';
    returns them in stream order with stream_start / stream_end set."""
    gaps = len(words) + 1
    if len(fillers) < gaps:
        raise ValueError(f'{len(fillers)} fillers cannot fill {gaps} gaps')
    words = [words[i] for i in rng.permutation(len(words))]
    fillers = [fillers[i] for i in rng.permutation(len(fillers))]
    gap_items = [[f] for f in fillers[:gaps]]
    for f in fillers[gaps:]:
        gap_items[int(rng.randint(gaps))].append(f)
    order = []
    for i, gap in enumerate(gap_items):
        order += gap
        if i < len(words):
            order.append(words[i])
    pos, out = 0, []
    for k, item in enumerate(order):
        out.append({**item, 'segment': k, 'stream_start': pos, 'stream_end': pos + item['samples']})
        pos += item['samples']
    return out


def check_layout(segments, window=WINDOW):
    """Every filler run between two words is at least one window long, and the
    stream starts and ends with one. Keeps every word's attribution interval
    (see overlaps()) free of every other word's."""
    run = 0
    for s in segments:
        if s['kind'] in ('positive', 'negative'):
            if run < window:
                raise ValueError(f'segment {s["segment"]}: only {run} filler samples before this word')
            run = 0
        else:
            run += s['samples']
    if run < window:
        raise ValueError(f'only {run} filler samples after the last word')


def exact_cuts(clips, sources, key=8, offset=100):
    """How many 1 s clips are sample-exact cuts of a source signal: a key of
    `key` samples at `offset` is looked up among every source position (sorted
    keys), then the whole clip is compared. {name: int16 array} each; returns
    [(clip, source, start)]."""
    def keys_of(x):
        return np.ascontiguousarray(np.asarray(x, '<i2')).view(f'V{2 * key}').ravel()
    names = sorted(sources)
    keys, where = [], []
    for j, name in enumerate(names):
        v = np.lib.stride_tricks.sliding_window_view(np.asarray(sources[name], '<i2'), key)
        keys.append(keys_of(v))
        where.append(np.stack([np.full(len(v), j), np.arange(len(v))], 1))
    keys, where = np.concatenate(keys), np.concatenate(where)
    order = np.argsort(keys, kind='stable')
    keys, where = keys[order], where[order]
    hits = []
    for clip in sorted(clips):
        c = clips[clip]
        q = keys_of(c[offset:offset + key])[0]
        for j, i in where[np.searchsorted(keys, q, 'left'):np.searchsorted(keys, q, 'right')]:
            start, src = int(i) - offset, sources[names[j]]
            if start >= 0 and np.array_equal(src[start:start + len(c)], c):
                hits.append((clip, names[j], start))
    return hits


# --- streaming primitives (pure) --------------------------------------------

class RingBuffer:
    """Fixed-capacity int16 ring: push() appends, overwriting the oldest
    samples; latest(n) returns the newest n samples as a contiguous copy."""

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError('capacity must be positive')
        self.buf = np.zeros(capacity, np.int16)
        self.capacity, self.head, self.count = capacity, 0, 0

    def push(self, x):
        x = np.asarray(x, np.int16)
        self.count += len(x)
        x = x[-self.capacity:]
        first = min(len(x), self.capacity - self.head)
        self.buf[self.head:self.head + first] = x[:first]
        self.buf[:len(x) - first] = x[first:]
        self.head = (self.head + len(x)) % self.capacity

    def latest(self, n):
        if not 0 < n <= min(self.capacity, self.count):
            raise ValueError(f'cannot return {n} samples: capacity {self.capacity}, pushed {self.count}')
        start = (self.head - n) % self.capacity
        if start + n <= self.capacity:
            return self.buf[start:start + n].copy()
        return np.concatenate([self.buf[start:], self.buf[:self.head]])


def window_ends(n_samples, window=WINDOW, hop=HOP):
    """Stream sample at which each window is complete: window, window + hop, ...
    up to n_samples. A trailing partial hop is not evaluated."""
    if window % hop:
        raise ValueError('window must be a whole number of hops')
    return list(range(window, n_samples + 1, hop))


def keyword_score(history):
    """Mean of the buffered posteriors; the best keyword class and its mean."""
    mean = np.mean(np.stack(history), axis=0)
    cls = int(np.argmax(mean[:len(KEYWORDS)]))
    return float(mean[cls]), cls


def gate(end, score, last_decision, threshold, refractory):
    """(state, fire) for one scored window: no decision within `refractory`
    samples of the previous one; otherwise fire at score >= threshold."""
    if last_decision is not None and end - last_decision < refractory:
        return 'refractory', False
    return ('decision', True) if score >= threshold else ('armed', False)


class Detector:
    """Smoothing (mean of the last N posteriors), threshold, refractory period.
    An undefined window (no positive sample, so the model's x / max(x) has no
    value) clears the smoothing history; no decision until N consecutive
    defined windows are buffered."""

    def __init__(self, smoothing_windows, threshold, refractory_samples):
        if smoothing_windows < 1 or not 0 < threshold <= 1 or refractory_samples < 0:
            raise ValueError('need smoothing >= 1, 0 < threshold <= 1, refractory >= 0')
        self.history = deque(maxlen=smoothing_windows)
        self.threshold, self.refractory = threshold, refractory_samples
        self.last = None

    def update(self, end, probs):
        """-> (score, keyword class, state, fired) for the window ending at `end`."""
        if probs is None:
            self.history.clear()
            return None, None, 'undefined', False
        self.history.append(probs)
        if len(self.history) < self.history.maxlen:
            return None, None, 'filling', False
        score, cls = keyword_score(self.history)
        state, fire = gate(end, score, self.last, self.threshold, self.refractory)
        if fire:
            self.last = end
        return score, cls, state, fire


def detector_from(params):
    return Detector(params['smoothing_windows'], params['threshold'], params['refractory_samples'])


def replay(ends, probs, params):
    """Offline replay of the online detector: (score, class, state, fired) per window."""
    d = detector_from(params)
    return [d.update(end, p) for end, p in zip(ends, probs)]


def decisions_of(ends, steps):
    """Per-window states and the decisions [(end, keyword class, score)] of a replay."""
    return ([state for _, _, state, _ in steps],
            [(end, cls, score) for end, (score, cls, _, fire) in zip(ends, steps) if fire])


def detect(ends, probs, params):
    return decisions_of(ends, replay(ends, probs, params))


# --- event matching and the ledger (pure) -----------------------------------

def overlaps(t, onset, end, window=WINDOW):
    """The window ending at t, [t - window, t), shares a sample with [onset, end)."""
    return t > onset and t - window < end


def majority_kind(t, segments, window=WINDOW):
    """The segment contributing the most samples to the window ending at t."""
    best, best_n = None, -1
    for s in segments:
        n = min(t, s['stream_end']) - max(t - window, s['stream_start'])
        if n > best_n:
            best, best_n = s, n
    return best


def ledger(decisions, segments, window=WINDOW):
    """Matches decisions to word events. A decision is attributed to the word
    (positive or negative clip) its window overlaps; check_layout() makes that
    word unique. Outcomes: hit (first decision of the event's class; latency =
    decision end sample - onset), wrong_class, duplicate, negative_word, or
    filler (no word in the window). Everything but a hit is a false activation."""
    words = [s for s in segments if s['kind'] in ('positive', 'negative')]
    events = {s['segment']: {'segment': s['segment'], 'kind': s['kind'], 'label': s['label'],
                             'label_name': s['label_name'], 'source': s['source'],
                             'onset': s['stream_start'], 'end': s['stream_end'],
                             'decision_end': None, 'latency_samples': None}
              for s in words}
    starts = [s['stream_start'] for s in words]
    out = []
    for t, cls, score in decisions:
        i = int(np.searchsorted(starts, t))     # words[i - 1] is the last word starting before t
        hit = [w for w in words[max(0, i - 2):i + 1] if overlaps(t, w['stream_start'], w['stream_end'], window)]
        if len(hit) > 1:
            raise ValueError(f'decision at {t} overlaps {len(hit)} words; the layout must separate them')
        d = {'end': t, 'class': cls, 'class_name': LABELS[cls], 'score': score}
        if hit:
            e = events[hit[0]['segment']]
            d['segment'] = e['segment']
            if e['kind'] == 'negative':
                d['outcome'] = 'negative_word'
            elif e['label'] != cls:
                d['outcome'] = 'wrong_class'
            elif e['decision_end'] is not None:
                d['outcome'] = 'duplicate'
            else:
                d['outcome'] = 'hit'
                e['decision_end'], e['latency_samples'] = t, t - e['onset']
        else:
            s = majority_kind(t, segments, window)
            d.update({'outcome': 'filler', 'segment': s['segment'], 'filler_kind': s['kind'],
                      'filler_source': s['source']})
        out.append(d)
    return [events[k] for k in sorted(events)], out


def poisson_interval(k, conf=0.95):
    """Exact (Garwood) two-sided interval for a Poisson mean from count k."""
    if k < 0:
        raise ValueError('count must be non-negative')
    alpha = (1 - conf) / 2

    def cdf(n, mu):        # P(X <= n), X ~ Poisson(mu), summed in log space (no underflow)
        if mu == 0:
            return 1.0
        return sum(math.exp(i * math.log(mu) - mu - math.lgamma(i + 1)) for i in range(n + 1))

    def solve(f, lo, hi):  # f increasing in mu; root by bisection
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2
    hi_bound = 10.0 + 10 * k
    upper = solve(lambda mu: alpha - cdf(k, mu), 0.0, hi_bound)
    lower = 0.0 if k == 0 else solve(lambda mu: (1 - cdf(k - 1, mu)) - alpha, 0.0, hi_bound)
    return lower, upper


def rate_per_hour(k, seconds):
    lo, hi = poisson_interval(k)
    h = seconds / 3600.0
    return {'count': k, 'hours': h, 'per_hour': k / h, 'poisson95_per_hour': [lo / h, hi / h]}


def latency_summary(samples):
    if not samples:
        return None
    s = np.asarray(samples, np.float64) / SAMPLE_RATE
    return {'n': len(s), 'median_s': float(np.median(s)), 'p95_s': float(np.percentile(s, 95)),
            'min_s': float(s.min()), 'max_s': float(s.max()), 'mean_s': float(s.mean())}


def refractory_exposed(events, decisions, refractory, window=WINDOW):
    """Positive events whose attribution interval (onset, end + window) is
    overlapped by the refractory period [t, t + refractory) of a decision not
    attributed to them: the detector could not fire for part of the event."""
    return [e['segment'] for e in events if e['kind'] == 'positive'
            and any(d.get('segment') != e['segment'] and d['end'] < e['end'] + window
                    and d['end'] + refractory > e['onset'] for d in decisions)]


def score_ledger(events, decisions, stream_seconds, refractory=None):
    """Misses (Wilson), false activations by outcome and filler kind (Poisson
    per hour of stream), the latency distribution of the hits, and (given the
    refractory period) how many hits and misses were refractory-exposed."""
    from corpus_eval import proportion
    positives = [e for e in events if e['kind'] == 'positive']
    hits = [e for e in positives if e['decision_end'] is not None]
    fa = [d for d in decisions if d['outcome'] != 'hit']
    exposed = set(refractory_exposed(events, decisions, refractory)) if refractory is not None else set()
    by = {}
    for d in fa:
        key = d['outcome'] if d['outcome'] != 'filler' else f'filler_{d["filler_kind"]}'
        by[key] = by.get(key, 0) + 1
    return {'positives': len(positives), 'hits': len(hits),
            'misses': proportion(len(positives) - len(hits), len(positives)),
            'missed_segments': [e['segment'] for e in positives if e['decision_end'] is None],
            'false_activations': rate_per_hour(len(fa), stream_seconds),
            'false_activations_by_kind': dict(sorted(by.items())),
            'latency_onset_to_decision': latency_summary([e['latency_samples'] for e in hits]),
            'latency_clip_end_to_decision': latency_summary(
                [e['decision_end'] - e['end'] for e in hits]) if hits else None,
            'decisions': len(decisions),
            **({} if refractory is None else {'refractory_exposed': {
                'hits': sum(e['decision_end'] is not None for e in positives if e['segment'] in exposed),
                'misses': sum(e['decision_end'] is None for e in positives if e['segment'] in exposed)}})}


def miss_anatomy(events, decisions, ends, probs, states, params, window=WINDOW):
    """Post hoc, descriptive. Per positive: the raw top-1 of the window whose
    end is nearest the clip's end (the window best aligned with the clip, the
    streaming analogue of Stage 2's isolated-clip call), and for each miss its
    cause: wrong_class_fired (another keyword fired during it), refractory (the
    true class reached the threshold only while refractory), or
    below_threshold, with the true class's highest smoothed score."""
    n, th = params['smoothing_windows'], params['threshold']
    hist, smooth = deque(maxlen=n), []
    for p in probs:                       # smoothed posteriors, buffered as the detector does
        if p is None:
            hist.clear()
            smooth.append(None)
            continue
        hist.append(p)
        smooth.append(np.mean(np.stack(hist), axis=0) if len(hist) == n else None)
    ends = np.asarray(ends)
    wrong = {d['segment'] for d in decisions if d['outcome'] == 'wrong_class'}
    out = []
    for e in events:
        if e['kind'] != 'positive':
            continue
        aligned = int(np.argmin(np.abs(ends - e['end'])))
        top1 = None if probs[aligned] is None else int(np.argmax(probs[aligned]))
        row = {'segment': e['segment'], 'label_name': e['label_name'], 'hit': e['decision_end'] is not None,
               'aligned_window_end': int(ends[aligned]), 'aligned_top1': top1,
               'aligned_top1_correct': top1 == e['label']}
        if not row['hit']:
            idx = range(int(np.searchsorted(ends, e['onset'], 'right')),
                        int(np.searchsorted(ends, e['end'] + window, 'left')))
            true = [(smooth[i][e['label']], states[i]) for i in idx if smooth[i] is not None]
            row['max_true_class_score'] = max((v for v, _ in true), default=None)
            row['cause'] = ('wrong_class_fired' if e['segment'] in wrong else
                            'refractory' if any(v >= th and st == 'refractory' for v, st in true) else
                            'below_threshold')
        out.append(row)
    return out


def anatomy_summary(rows):
    from corpus_eval import proportion
    misses = [r for r in rows if not r['hit']]
    causes = {}
    for r in misses:
        causes[r['cause']] = causes.get(r['cause'], 0) + 1
    scores = [r['max_true_class_score'] for r in misses if r['cause'] == 'below_threshold'
              and r['max_true_class_score'] is not None]
    return {'positives_aligned_window_top1_correct': proportion(sum(r['aligned_top1_correct'] for r in rows),
                                                                len(rows)),
            'misses_by_cause': dict(sorted(causes.items())),
            'misses_with_aligned_top1_correct': sum(r['aligned_top1_correct'] for r in misses),
            'hits_with_aligned_top1_wrong': sum(not r['aligned_top1_correct'] for r in rows if r['hit']),
            'below_threshold_max_true_class_score': None if not scores else {
                'median': float(np.median(scores)), 'max': float(max(scores)),
                'at_least_0_5': sum(bool(v >= 0.5) for v in scores), 'n': len(scores)}}


def choose(results):
    """The grid point that minimizes misses + false activations; ties go to
    lower median latency, higher threshold, longer refractory, fewer windows."""
    def key(r):
        lat = r['median_latency_s'] if r['median_latency_s'] is not None else math.inf
        return (r['misses'] + r['false_activations'], lat, -r['threshold'], -r['refractory_s'],
                r['smoothing_windows'])
    return min(results, key=key)


# --- I/O ---------------------------------------------------------------------

def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def read_segments(name):
    rows = read_csv(segments_csv(name))
    for r in rows:
        for k in ('segment', 'label', 'source_start', 'samples', 'stream_start', 'stream_end'):
            r[k] = int(r[k])
    return rows


def pcm_sha256(samples):
    return hashlib.sha256(np.asarray(samples, '<i2').tobytes()).hexdigest()


def write_wav(path, samples):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.asarray(samples, '<i2').tobytes())


# --- modes -------------------------------------------------------------------

def build(a):
    import tarfile
    from kws_corpus import (BACKGROUND, SILENCE, STAGE2_PINS, TEST_ARCHIVE, TRAIN_ARCHIVE, UNKNOWN, ARCHIVES,
                            check_archive)
    from mfcc import decode_wav
    if sha(CLIPS) != STAGE2_PINS['clips_sha256']:
        raise SystemExit(f'FAIL: {CLIPS} does not match Stage 2 (make kws-stage3-clips)')
    kws01 = {r['archive_path'] for r in read_csv(CLIPS)}
    test, train = check_archive(TEST_ARCHIVE), check_archive(TRAIN_ARCHIVE)
    clips = {}
    with tarfile.open(test, 'r:gz') as t:
        for m in t:
            p = os.path.normpath(m.name)
            if m.isfile() and p.endswith('.wav') and p not in kws01:
                clips[p] = decode_wav(t.extractfile(m).read())
    noise = {}
    with tarfile.open(train, 'r:gz') as t:
        for m in t:
            p = os.path.normpath(m.name)
            if m.isfile() and p.startswith(BACKGROUND + '/') and p.endswith('.wav'):
                noise[p] = decode_wav(t.extractfile(m).read())
    if any(len(s) != SAMPLE_RATE for s in clips.values()):
        raise SystemExit('FAIL: a test clip is not one second long')
    folder = {p: os.path.basename(os.path.dirname(p)) for p in clips}
    words = [p for p in clips if folder[p] in KEYWORDS or folder[p] == UNKNOWN]
    silence = [p for p in clips if folder[p] == SILENCE]

    split = np.random.RandomState(SPLIT_SEED)
    speakers = dict(zip(STREAMS, split_half({speaker_of(p) for p in words}, split)))
    silences = dict(zip(STREAMS, split_half(silence, split)))
    cuts = exact_cuts({p: clips[p] for p in silence}, noise)
    summary = {'archives': {n: {'url': u, 'size': s, 'sha256': h} for n, (u, s, h) in ARCHIVES.items()},
               'excluded': {'kws01_clips': len(kws01), 'clips_sha256': STAGE2_PINS['clips_sha256']},
               'window_samples': WINDOW, 'hop_samples': HOP, 'sample_rate': SAMPLE_RATE,
               'split': {'seed': SPLIT_SEED,
                         'rule': 'speakers of the non-kws01 word clips and the non-kws01 _silence_ clips, each '
                                 'sorted and permuted by one RandomState(seed) in that order; first half dev, '
                                 'second half eval. Each _background_noise_ file: first half of its samples '
                                 'dev, second half eval',
                         'speakers': {k: len(v) for k, v in speakers.items()},
                         'silence_clips': {k: len(v) for k, v in silences.items()}},
               'silence_clips_that_are_exact_noise_cuts': len(cuts),
               'composition': {'positives_per_keyword': POSITIVES_PER_KEYWORD, 'negatives': NEGATIVES,
                               'noise_section_samples': list(NOISE_SECTION_SAMPLES),
                               'fillers': 'every silence clip of the stream and every noise section of its '
                                          'noise halves, each used once'},
               'streams': {}}
    STAGE4.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for half, name in enumerate(STREAMS):
        rng = np.random.RandomState(STREAM_SEEDS[name])
        stream_speakers = set(speakers[name])
        pool = {p for p in words if speaker_of(p) in stream_speakers}
        chosen = []
        for k, word in enumerate(KEYWORDS):
            cand = sorted(p for p in pool if folder[p] == word)
            chosen += [('positive', k, cand[i]) for i in sorted(rng.choice(len(cand), POSITIVES_PER_KEYWORD,
                                                                          replace=False))]
        cand = sorted(p for p in pool if folder[p] == UNKNOWN)
        chosen += [('negative', UNKNOWN_LABEL, cand[i]) for i in sorted(rng.choice(len(cand), NEGATIVES,
                                                                                   replace=False))]
        items = [{'kind': kind, 'label': k, 'source': p, 'source_start': 0, 'samples': SAMPLE_RATE,
                  'speaker': speaker_of(p), 'pcm': clips[p]} for kind, k, p in chosen]
        fillers = [{'kind': 'silence', 'label': SILENCE_LABEL, 'source': p, 'source_start': 0,
                    'samples': SAMPLE_RATE, 'speaker': '', 'pcm': clips[p]} for p in silences[name]]
        for p in sorted(noise):
            n = len(noise[p])
            lo, hi = (0, n // 2) if half == 0 else (n // 2, n)
            for s, e in noise_sections(hi - lo, rng):
                fillers.append({'kind': 'noise', 'label': SILENCE_LABEL, 'source': p, 'source_start': lo + s,
                                'samples': e - s, 'speaker': '', 'pcm': noise[p][lo + s:lo + e]})
        segments = layout(items, fillers, rng)
        check_layout(segments)
        pcm = np.concatenate([s['pcm'] for s in segments])
        write_wav(stream_wav(name), pcm)
        rows = [{**{k: s[k] for k in SEGMENT_FIELDS if k not in ('label_name', 'pcm_sha256')},
                 'label_name': LABELS[s['label']], 'pcm_sha256': pcm_sha256(s['pcm'])} for s in segments]
        with open(segments_csv(name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(SEGMENT_FIELDS))
            w.writeheader()
            w.writerows(rows)
        kinds = [s['kind'] for s in segments]
        summary['streams'][name] = {
            'seed': STREAM_SEEDS[name], 'samples': len(pcm), 'seconds': len(pcm) / SAMPLE_RATE,
            'windows': len(window_ends(len(pcm))),
            'segments': {k: kinds.count(k) for k in SEGMENT_KINDS},
            'seconds_by_kind': {k: sum(s['samples'] for s in segments if s['kind'] == k) / SAMPLE_RATE
                                for k in SEGMENT_KINDS},
            'speakers': len({s['speaker'] for s in segments if s['speaker']}),
            'wav': str(stream_wav(name)), 'wav_sha256': sha(stream_wav(name)), 'pcm_sha256': pcm_sha256(pcm),
            'segments_csv': str(segments_csv(name)), 'segments_csv_sha256': sha(segments_csv(name))}
    dev, ev = (read_segments(n) for n in STREAMS)
    shared = {(s['source'], s['source_start']) for s in dev} & {(s['source'], s['source_start']) for s in ev}
    if shared or {s['speaker'] for s in dev if s['speaker']} & {s['speaker'] for s in ev if s['speaker']}:
        raise SystemExit('FAIL: the development and evaluation streams share audio or speakers')
    summary['disjoint'] = {'shared_sources': 0, 'shared_speakers': 0}
    STREAMS_JSON.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['streams'], indent=2))


def warmup(front, backend, raw, n):
    x = front.features(waveform(raw))
    for _ in range(n):
        backend.infer(x)


def run_stream(path, front, backend, params, warm):
    """The measured loop. Per hop: read hop samples from the file, push them
    into the ring, copy out the newest window, x / max(x), MFCC, synchronous
    infer, then (with params) host softmax + detector. Timed per window with
    perf_counter_ns; the sample-clock fields carry no wall time."""
    rows, detector = [], (detector_from(params) if params else None)
    ring = RingBuffer(RING_CAPACITY)
    with wave.open(str(path), 'rb') as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
            raise SystemExit(f'FAIL: {path} is not mono 16-bit {SAMPLE_RATE} Hz')
        n = w.getnframes()
        ends = window_ends(n)
        warmup(front, backend, np.frombuffer(w.readframes(WINDOW), '<i2'), warm)   # discarded
        w.rewind()
        ring.push(np.frombuffer(w.readframes(WINDOW - HOP), '<i2'))                 # pre-fill, untimed
        loop_start = time.perf_counter_ns()
        for k, end in enumerate(ends):
            t0 = time.perf_counter_ns()
            chunk = np.frombuffer(w.readframes(HOP), '<i2')
            t1 = time.perf_counter_ns()
            ring.push(chunk)
            x = ring.latest(WINDOW)
            t2 = time.perf_counter_ns()
            peak = int(x.max())
            logits, probs = None, None
            if peak > 0:
                wav = waveform(x)
                t3 = time.perf_counter_ns()
                feats = front.features(wav)
                t4 = time.perf_counter_ns()
                logits = np.asarray(backend.infer(feats), np.float32).reshape(-1)
                t5 = time.perf_counter_ns()
                probs = softmax(logits)
            else:
                t3 = t4 = t5 = time.perf_counter_ns()
            score, cls, state, fire = detector.update(end, probs) if detector else (None, None, None, False)
            t6 = time.perf_counter_ns()
            if ring.count != end:
                raise SystemExit(f'FAIL: ring holds {ring.count} samples at window end {end}')
            rows.append({'window': k, 'end_sample': end, 'peak': peak,
                         'logits': None if logits is None else logits.tolist(),
                         'score': score, 'class': cls, 'state': state, 'decision': fire,
                         'read_us': (t1 - t0) / 1000, 'ring_us': (t2 - t1) / 1000,
                         'preprocess_us': (t3 - t2) / 1000, 'mfcc_us': (t4 - t3) / 1000,
                         'inference_us': (t5 - t4) / 1000, 'postprocess_us': (t6 - t5) / 1000,
                         'total_us': (t6 - t0) / 1000})
        loop_ns = time.perf_counter_ns() - loop_start
    return rows, n, loop_ns


def run(a):
    requested = None
    if a.cpus:
        requested = parse_cpu_list(a.cpus)
        os.sched_setaffinity(0, requested)        # before the runtime starts its threads
    allowed = cpus_allowed()
    if requested is not None and allowed != requested:
        raise SystemExit(f'FAIL: process may run on cpus {allowed}, requested {requested}')
    streams = json.loads(STREAMS_JSON.read_text())
    want = streams['streams'][a.stream]['wav_sha256']
    if sha(a.wav) != want:
        raise SystemExit(f'FAIL: {a.wav} does not match the {a.stream} stream SHA256 {want}')
    params = None
    if a.params:
        params = json.loads(Path(a.params).read_text())['parameters']
        if (params['window_samples'], params['hop_samples']) != (WINDOW, HOP):
            raise SystemExit('FAIL: the frozen parameters were tuned for another window or hop')
    front = MfccFrontEnd()
    backend = OrtBackend(a.model) if a.backend == 'ort' else RknnBackend(a.model, a.core_mask)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    load_pre, freq_pre, start = loadavg(), cpufreq_snapshot(), datetime.now(timezone.utc).isoformat()
    try:
        rows, n, loop_ns = run_stream(a.wav, front, backend, params, a.warmup)
    finally:
        backend.close()
    meta = {'utc_start': start, 'utc_end': datetime.now(timezone.utc).isoformat(),
            'stream': a.stream, 'wav_file': a.wav, 'wav_sha256': want, 'stream_samples': n,
            'windows': len(rows), 'window_samples': WINDOW, 'hop_samples': HOP, 'ring_capacity': RING_CAPACITY,
            'warmup_windows': a.warmup, 'loop_wall_ns': loop_ns,
            'params_file': a.params, 'params_sha256': sha(a.params) if a.params else None, 'parameters': params,
            'backend': a.backend, 'runtime': backend.runtime, 'runtime_version': backend.runtime_version,
            'runtime_library': getattr(backend, 'runtime_library', None),
            'npu_core_mask_requested': getattr(backend, 'core_mask_requested', None),
            'npu_core_mask_accepted': None,  # not exposed by RKNNLite
            'cpus_requested': requested, 'cpus_allowed': allowed,
            'thread_env': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
            'cpufreq_pre': freq_pre, 'cpufreq_post': cpufreq_snapshot(),
            'model_file': a.model, 'model_sha256': sha(a.model),
            'feature_extractor': {'module': 'mfcc.py', 'sha256': sha(MFCC_SOURCE)},
            'timestamp_domain': 'end_sample and every detection time are stream sample indices (16 kHz); '
                                'the *_us fields are host wall time and never enter detection latency',
            'clock': 'time.perf_counter_ns',
            'timing': 'per window: read (hop samples from the WAV file -> int16), ring (push + copy of the '
                      'newest window), preprocess (x / max(x)), mfcc, inference (synchronous call wall time, '
                      'not accelerator time), postprocess (float64 softmax + detector); playback is unpaced',
            'script_sha256': sha(__file__), 'numpy_version': np.__version__, **git_provenance(),
            'container_image': os.environ.get('CONTAINER_IMAGE'),
            'container_image_id': os.environ.get('CONTAINER_IMAGE_ID') or None,
            'resolved_packages': resolved_packages(), 'host': host_provenance(),
            'loadavg_pre': load_pre, 'loadavg_post': loadavg()}
    (out / ROWS).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    meta['rows_sha256'] = sha(out / ROWS)
    (out / RUN).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({k: meta[k] for k in ('stream', 'windows', 'loop_wall_ns', 'cpus_allowed', 'model_sha256',
                                           'runtime_library')}, indent=2))


def load_run(d):
    d = Path(d)
    meta = json.loads((d / RUN).read_text())
    if sha(d / ROWS) != meta['rows_sha256']:
        raise SystemExit(f'FAIL: {d / ROWS} does not match its run record')
    rows = [json.loads(line) for line in (d / ROWS).read_text().splitlines() if line.strip()]
    if [r['end_sample'] for r in rows] != window_ends(meta['stream_samples']):
        raise SystemExit(f'FAIL: {d}: windows do not follow the schedule')
    probs = [None if r['logits'] is None else softmax(np.asarray(r['logits'], np.float32)) for r in rows]
    return meta, rows, probs


def stream_seconds(name):
    return json.loads(STREAMS_JSON.read_text())['streams'][name]['seconds']


def tune(a):
    meta, rows, probs = load_run(a.run)
    if meta['stream'] != 'dev':
        raise SystemExit('FAIL: parameters are tuned on the development stream only')
    if meta['backend'] != 'ort':
        raise SystemExit('FAIL: tuning uses the host fp32 run')
    segments = read_segments('dev')
    ends = [r['end_sample'] for r in rows]
    seconds = stream_seconds('dev')
    results = []
    for n in GRID['smoothing_windows']:
        for th in GRID['threshold']:
            for r in GRID['refractory_s']:
                params = {'smoothing_windows': n, 'threshold': th, 'refractory_samples': int(r * SAMPLE_RATE)}
                _, decisions = detect(ends, probs, params)
                events, scored = ledger(decisions, segments)
                s = score_ledger(events, scored, seconds)
                lat = s['latency_onset_to_decision']
                results.append({'smoothing_windows': n, 'threshold': th, 'refractory_s': r,
                                'misses': s['misses']['k'], 'false_activations': s['false_activations']['count'],
                                'median_latency_s': None if lat is None else lat['median_s'],
                                'p95_latency_s': None if lat is None else lat['p95_s']})
    best = choose(results)
    params = {'window_samples': WINDOW, 'hop_samples': HOP, 'smoothing_windows': best['smoothing_windows'],
              'threshold': best['threshold'], 'refractory_samples': int(best['refractory_s'] * SAMPLE_RATE)}
    _, decisions = detect(ends, probs, params)
    events, scored = ledger(decisions, segments)
    with open(GRID_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    frozen = {'parameters': params,
              'score': 'float64 host softmax of the 12 logits; mean over the last smoothing_windows windows; '
                       'score = the largest mean among the ten keyword classes, class = its argmax',
              'decision': 'fire when score >= threshold and at least refractory_samples have passed since the '
                          'previous decision (any class); an undefined window (max sample <= 0) clears the '
                          'smoothing history; no decision until smoothing_windows defined windows are buffered',
              'grid': GRID, 'objective': OBJECTIVE, 'grid_csv': str(GRID_CSV), 'grid_csv_sha256': sha(GRID_CSV),
              'tuned_on': {'stream': 'dev', 'wav_sha256': meta['wav_sha256'], 'run_dir': str(a.run),
                           'rows_sha256': meta['rows_sha256'], 'model_sha256': meta['model_sha256'],
                           'backend': meta['backend']},
              'dev_result': score_ledger(events, scored, seconds, params['refractory_samples'])}
    PARAMS.write_text(json.dumps(frozen, indent=2) + '\n')
    print(json.dumps({'parameters': params, 'dev_result': {k: frozen['dev_result'][k] for k in (
        'misses', 'false_activations', 'false_activations_by_kind', 'latency_onset_to_decision')}}, indent=2))


def analyze(a):
    from corpus_eval import mcnemar_exact
    frozen = json.loads(PARAMS.read_text())
    params = frozen['parameters']
    streams = json.loads(STREAMS_JSON.read_text())
    if sha(segments_csv('eval')) != streams['streams']['eval']['segments_csv_sha256']:
        raise SystemExit('FAIL: the evaluation manifest differs from streams.json')
    segments = read_segments('eval')
    seconds = stream_seconds('eval')
    result = {'parameters': params, 'params_sha256': sha(PARAMS), 'stream': streams['streams']['eval']}

    def load(dirs, model_sha):
        runs = []
        for d in dirs:
            meta, rows, probs = load_run(d)
            if (meta['stream'], meta['wav_sha256'], meta['params_sha256'], meta['model_sha256']) != (
                    'eval', streams['streams']['eval']['wav_sha256'], sha(PARAMS), model_sha):
                raise SystemExit(f'FAIL: {d} is not the pre-registered stream / parameters / model')
            ends = [r['end_sample'] for r in rows]
            steps = replay(ends, probs, params)
            states, decisions = decisions_of(ends, steps)
            online = [(r['end_sample'], r['class'], r['score']) for r in rows if r['decision']]
            events, scored = ledger(decisions, segments)
            anatomy = miss_anatomy(events, scored, ends, probs, states, params)
            score_diff = [abs(x[0] - r['score']) for x, r in zip(steps, rows)
                          if x[0] is not None and r['score'] is not None]
            scored_rows = [r for r in rows if r['logits'] is not None]
            timing = {k: {**percentiles([r[k] for r in scored_rows]),
                          'p99_us': float(np.percentile([r[k] for r in scored_rows], 99))} for k in TIMED}
            loop_s = meta['loop_wall_ns'] / 1e9
            runs.append({'dir': str(d), 'meta': meta, 'rows': rows, 'events': events, 'decisions': scored,
                         'anatomy': anatomy,
                         'summary': {
                             'online_decisions_equal_offline': online == decisions
                             and [r['state'] for r in rows] == states,
                             'online_vs_offline': {   # the strict check above also compares float64 scores
                                 'states_equal': [r['state'] for r in rows] == states,
                                 'decision_times_and_classes_equal': [d[:2] for d in online]
                                 == [d[:2] for d in decisions],
                                 'score_max_abs_difference': max(score_diff),
                                 'windows_with_score_difference': sum(v > 0 for v in score_diff)},
                             'miss_anatomy_post_hoc': anatomy_summary(anatomy),
                             'undefined_windows': states.count('undefined'),
                             **score_ledger(events, scored, seconds, params['refractory_samples']),
                             'wall_clock_not_detection_latency': {
                                 'windows': len(rows), 'loop_wall_s': loop_s,
                                 'windows_per_s': len(rows) / loop_s, 'required_windows_per_s': SAMPLE_RATE / HOP,
                                 'stream_s_per_wall_s': meta['stream_samples'] / SAMPLE_RATE / loop_s,
                                 'stages': timing}},
                         'provenance': {k: meta.get(k) for k in (
                             'utc_start', 'utc_end', 'git_commit', 'git_dirty', 'script_sha256', 'model_sha256',
                             'runtime', 'runtime_version', 'runtime_library', 'cpus_requested', 'cpus_allowed',
                             'thread_env', 'cpufreq_pre', 'cpufreq_post', 'loadavg_pre', 'loadavg_post',
                             'container_image', 'container_image_id', 'feature_extractor', 'params_sha256')}})
        return runs

    def logits(run):
        return np.array([r['logits'] if r['logits'] is not None else [np.nan] * len(LABELS)
                         for r in run['rows']], np.float64)

    def compare(x, y):
        """Paired comparison of two runs over the same stream: per-event
        outcome (exact McNemar), latency on events both hit, decisions."""
        ex, ey = ({e['segment']: e for e in r['events'] if e['kind'] == 'positive'} for r in (x, y))
        x_only = sorted(k for k in ex if ex[k]['decision_end'] is not None and ey[k]['decision_end'] is None)
        y_only = sorted(k for k in ex if ey[k]['decision_end'] is not None and ex[k]['decision_end'] is None)
        both = [k for k in ex if ex[k]['decision_end'] is not None and ey[k]['decision_end'] is not None]
        diff = [(ey[k]['latency_samples'] - ex[k]['latency_samples']) / SAMPLE_RATE for k in both]
        dx = {(d['end'], d['class']) for d in x['decisions']}
        dy = {(d['end'], d['class']) for d in y['decisions']}
        lx, ly = logits(x), logits(y)
        fax = sum(d['outcome'] != 'hit' for d in x['decisions'])
        fay = sum(d['outcome'] != 'hit' for d in y['decisions'])
        return {'hit_a_missed_b': x_only, 'hit_b_missed_a': y_only,
                'mcnemar_exact_p': mcnemar_exact(len(x_only), len(y_only)),
                'latency_b_minus_a_s': {'events_hit_by_both': len(both),
                                        'identical': sum(v == 0 for v in diff),
                                        'min': min(diff) if diff else None, 'max': max(diff) if diff else None,
                                        'median': float(np.median(diff)) if diff else None},
                'false_activations': {'a': fax, 'b': fay,
                                      'exact_conditional_p': mcnemar_exact(fax, fay)},
                'decisions_identical': dx == dy, 'decisions_only_a': len(dx - dy), 'decisions_only_b': len(dy - dx),
                'logits_bit_identical': bool(np.array_equal(lx, ly, equal_nan=True)),
                'logits_max_abs_difference': float(np.nanmax(np.abs(lx - ly))),
                'window_top1_agreement': float(np.mean(np.argmax(np.nan_to_num(lx, nan=-np.inf), 1)
                                                       == np.argmax(np.nan_to_num(ly, nan=-np.inf), 1)))}

    host = load(a.host, STAGE2['logits_onnx_sha256']) if a.host else []           # ORT fp32
    board = load(a.board, STAGE2['fp16_logits_rknn_sha256']) if a.board else []   # measured fp16 RKNN
    for label, runs in (('host', host), ('board', board)):
        result[label] = [{'dir': r['dir'], 'provenance': r['provenance'], **r['summary']} for r in runs]
    if len(host) > 1:
        result['host_repeat'] = compare(host[0], host[1])
    if len(board) > 1:
        result['board_determinism'] = [compare(board[0], b) for b in board[1:]]
    if host and board:
        result['host_vs_board'] = compare(host[0], board[0])
    ref = (board or host)[0]
    result['ledger'] = {'source': ref['dir'], 'events': ref['events'], 'decisions': ref['decisions'],
                        'miss_anatomy_post_hoc': ref['anatomy']}
    if host and board:
        hx = {e['segment']: e for e in host[0]['events']}
        result['ledger']['host_events'] = [hx[e['segment']] for e in ref['events']]
        result['ledger']['host_decisions'] = host[0]['decisions']
    Path(a.out).write_text(json.dumps(result, indent=2) + '\n')
    brief = {k: [{kk: r[kk] for kk in ('misses', 'false_activations', 'false_activations_by_kind',
                                       'latency_onset_to_decision', 'online_decisions_equal_offline')}
                 for r in result[k]] for k in ('host', 'board') if result.get(k)}
    for k in ('host_vs_board', 'board_determinism', 'host_repeat'):
        if k in result:
            brief[k] = result[k]
    print(json.dumps(brief, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['build', 'run', 'tune', 'analyze'])
    p.add_argument('--stream', choices=STREAMS, help='run: which stream')
    p.add_argument('--wav', help='run: the stream WAV (default artifacts/kws_stage4/<stream>_stream.wav)')
    p.add_argument('--backend', choices=['ort', 'rknn'])
    p.add_argument('--model')
    p.add_argument('--core-mask', choices=list(RknnBackend.CORE_MASKS), default='0')
    p.add_argument('--cpus', help="run: set this process's CPU affinity (kernel cpu-list) and verify it")
    p.add_argument('--params', help='run: frozen parameters (online detection); absent = logits only')
    p.add_argument('--warmup', type=int, default=WARMUP)
    p.add_argument('--run', help='tune: the host fp32 development-stream run dir')
    p.add_argument('--host', nargs='*', default=[], help='analyze: host (ORT) evaluation run dirs')
    p.add_argument('--board', nargs='*', default=[], help='analyze: board (RKNN) evaluation run dirs')
    p.add_argument('--out', help='run: results dir; analyze: JSON report')
    a = p.parse_args()
    if a.mode == 'run':
        if not (a.stream and a.backend and a.model and a.out):
            p.error('--mode run needs --stream, --backend, --model, --out')
        a.wav = a.wav or str(stream_wav(a.stream))
    if a.mode == 'tune' and not a.run:
        p.error('--mode tune needs --run')
    if a.mode == 'analyze' and not (a.out and (a.host or a.board)):
        p.error('--mode analyze needs --out and run dirs')
    if a.warmup < 0:
        p.error('warmup must not be negative')
    {'build': build, 'run': run, 'tune': tune, 'analyze': analyze}[a.mode](a)


if __name__ == '__main__':
    main()
