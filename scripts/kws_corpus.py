#!/usr/bin/env python3
"""KWS Stage 2 fixed corpus (issue #3): MLPerf Tiny's kws01 test-file list,
features generated once with the reference MFCC pipeline, SHA256-pinned.
Not the board; two stages in two containers:

  --stage fetch      rkbase
      Downloads the two Speech Commands v2 archives (if absent) and refuses
      any whose size or SHA256 differs from the TFDS checksums.tsv pin.
  --stage features   rkbase-kws (TensorFlow)
      Rebuilds TFDS's `speech_commands` test-split read order, takes its first
      1000 clips (how make_bin_files.py made kws01), and requires their labels
      to equal upstream's kws01 y_labels.csv row for row. Extracts only those
      WAVs, computes MFCCs with get_dataset.py's TensorFlow ops, and checks
      them against upstream's published int8 kws01 bins. Draws an int8
      calibration set from the TRAIN split (never the test split). Writes
      everything under artifacts/kws_corpus/ with a SHA256 manifest.
  --stage clips      rkbase (Stage 3; no TensorFlow, test archive only)
      Rebuilds only the kws01 clip list and WAVs, and refuses any result
      that differs from Stage 2's recorded clip-list and WAV SHA256s.

The kws01 list exists upstream only as y_labels.csv (index + label); the
EEMBC bins are int8, already quantized for the int8 model. The order rebuild
is therefore verified twice: by all 1000 labels, and by the bins.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import tarfile
from pathlib import Path

import numpy as np

from benchmark import sha
from mfcc import (LOG_OFFSET, LOWER_HZ, MEL_BINS, SAMPLE_RATE, SHIFT_OFFSET, SHIFT_PADDING, STRIDE_SAMPLES,
                  UPPER_HZ, WINDOW_SAMPLES, decode_wav)
from prepare_kws import COEFFS, FRAMES, LABELS, MLPERF_TINY_COMMIT, SRC, nhwc_to_nchw

# TFDS speech_commands (builder 0.0.3) download pins, from
# tensorflow/datasets tensorflow_datasets/datasets/speech_commands/checksums.tsv
ARCHIVE_DIR = Path('artifacts/speech_commands_v2')
TRAIN_ARCHIVE = 'speech_commands_v0.02.tar.gz'
TEST_ARCHIVE = 'speech_commands_test_set_v0.02.tar.gz'
ARCHIVES = {  # name: (url, size, SHA256)
    TRAIN_ARCHIVE: ('http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz', 2428923189,
                    'af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58'),
    TEST_ARCHIVE: ('http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz', 112563277,
                   'cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df'),
}
# mlcommons/tiny v1.1 (same commit as Stage 0): the kws01 list
KWS01_LABELS = SRC / 'kws01_y_labels.csv'
KWS01_LABELS_UPSTREAM = 'evaluation/datasets/kws01/y_labels.csv'
KWS01_LABELS_SHA256 = '6cb3709762d53fe64eb00eaf4a75796248bb3c1386f1d1f93ccdb07b071e9698'
KWS01_SIZE = 1000
# eembc/energyrunner: upstream's published int8 MFCC bins for the same list
EEMBC_COMMIT = 'cf7c2f2634608a7c0ea7458ab7cb3379f2863424'
EEMBC_BINS = Path('artifacts/kws01_eembc')
EEMBC_BINS_SHA256 = 'c2e5f02def82726f5c49dfe85c311c52f295ad68561f6bae89931fdadaaedc73'  # all bins, list order

# TFDS test-split read order, reconstructed (and verified against kws01):
# examples sorted by md5(salt=split name + example key), written to 4 shards
# with round()-ed boundaries, read back by tf.data interleave(16, block 16).
TFDS_SALT, TFDS_SHARDS, TFDS_CYCLE, TFDS_BLOCK = 'test', 4, 16, 16
WORDS, SILENCE, UNKNOWN, BACKGROUND = LABELS[:10], '_silence_', '_unknown_', '_background_noise_'
TFDS_VALIDATION_EXTRA = f'{BACKGROUND}/running_tap.wav'  # TFDS moves it into validation

# int8 calibration (variant b): TRAIN split only; 10 clips per class and
# seed 2, as upstream mk_cal_set.py does for its validation-split set
CALIBRATION_PER_CLASS, CALIBRATION_SEED = 10, 2

CORPUS = Path('artifacts/kws_corpus')
FEATURES = CORPUS / 'test_features.npy'
CLIPS = CORPUS / 'test_clips.csv'
WAV_DIR = CORPUS / 'wav'
CAL_DIR = CORPUS / 'calibration'
CAL_DATASET = CORPUS / 'calibration_dataset.txt'
CAL_CLIPS = CORPUS / 'calibration_clips.csv'
MANIFEST = CORPUS / 'kws_corpus_manifest.json'
EXPORT_MANIFEST = Path('artifacts/kws_export.json')
# Stage 2's recorded outputs (docs/results-kws-stage2.md); Stage 3 rebuilds the clips to these
STAGE2_PINS = {'clips_sha256': '59f99a0330ec5b6dacd3a47a3959c267697b71dbc02ef0860a91cdb2629dd889',
               'wav_list_sha256': '56447c944d0cd2af8e8d5a151b961c0e7bb2f8b25d5f55133c3b7057e1691f74'}

Y_LABEL_ROW = re.compile(r'tst_(\d{6})_([A-Za-z]+)_(\d+)\.bin')


def parse_y_labels(text, n_classes=len(LABELS)):
    """kws01 y_labels.csv rows `tst_NNNNNN_<Label>_<k>.bin, 12, k` -> [(name, k)].
    Refuses gaps, out-of-order indices, a wrong class count, and a file name
    whose word or number disagrees with its label column."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        name, count, label = (f.strip() for f in line.split(','))
        m = Y_LABEL_ROW.fullmatch(name)
        if not m or int(count) != n_classes:
            raise ValueError(f'malformed kws01 row: {line!r}')
        k = int(label)
        if int(m.group(1)) != len(rows) or not 0 <= k < n_classes:
            raise ValueError(f'kws01 row out of order or label out of range: {line!r}')
        if int(m.group(3)) != k or m.group(2).lower() != LABELS[k]:
            raise ValueError(f'kws01 file name disagrees with its label: {line!r}')
        rows.append((name, k))
    return rows


def tfds_example(path):
    """TFDS speech_commands key and label index for an archive member path:
    key `<folder>_<file>`; the 10 words, _silence_ / _background_noise_ ->
    silence, any other folder -> unknown."""
    folder, wav = os.path.split(os.path.normpath(path))
    word = os.path.basename(folder)
    if word in WORDS:
        label = WORDS.index(word)
    elif word in (SILENCE, BACKGROUND):
        label = LABELS.index('silence')
    else:
        label = LABELS.index('unknown')
    return f'{word}_{wav}', label


def tfds_hash(salt, key):
    """tfds.core.hashing.Hasher: md5 seeded with the salt, then the key."""
    h = hashlib.md5(salt.encode())
    h.update(key.encode())
    return int(h.hexdigest(), 16)


def shard_boundaries(n, shards):
    """tfds shard_utils: shard i ends at round(n * (i + 1) / shards)."""
    if not 0 < shards <= n:
        raise ValueError(f'cannot split {n} examples into {shards} shards')
    return [int(round(n * (i + 1) / shards)) for i in range(shards)]


def interleave_order(n, shards, cycle=TFDS_CYCLE, block=TFDS_BLOCK):
    """Positions in shard-written order, as tf.data interleave reads them:
    `block` consecutive examples from each open shard in turn; an exhausted
    shard's slot goes to the next unopened shard."""
    ends = shard_boundaries(n, shards)
    pos = [0] + ends[:-1]
    active, nxt, out = list(range(min(shards, cycle))), min(shards, cycle), []
    while active:
        for s in active:
            take = min(block, ends[s] - pos[s])
            out.extend(range(pos[s], pos[s] + take))
            pos[s] += take
        refill = []
        for s in active:
            if pos[s] < ends[s]:
                refill.append(s)
            elif nxt < shards:
                refill.append(nxt)
                nxt += 1
        active = refill
    return out


def tfds_read_order(keys, salt=TFDS_SALT, shards=TFDS_SHARDS):
    """Keys in the order `tfds.load(split=salt)` yields them (no file shuffling)."""
    written = sorted(keys, key=lambda k: tfds_hash(salt, k))
    return [written[i] for i in interleave_order(len(written), shards)]


def train_split(wavs, validation, testing):
    """TFDS train split membership: every archive WAV in neither list, with
    running_tap.wav moved to validation. Paths are normalized first."""
    norm = os.path.normpath
    held_out = {norm(p) for p in validation} | {norm(p) for p in testing} | {TFDS_VALIDATION_EXTRA}
    return sorted(p for p in map(norm, wavs) if p not in held_out)


def background_segment_starts(n_samples):
    """TFDS cuts each _background_noise_ file into 1 s silence examples every 0.5 s."""
    return list(range(0, n_samples - SAMPLE_RATE, SAMPLE_RATE // 2))


def select_calibration(candidates, per_class=CALIBRATION_PER_CLASS, seed=CALIBRATION_SEED):
    """candidates: {label index: [ids]}. `per_class` ids drawn without
    replacement from each class's sorted candidates by one RandomState(seed)
    in class order; returns [(label, id)] sorted."""
    rng = np.random.RandomState(seed)
    chosen = []
    for label in sorted(candidates):
        pool = sorted(candidates[label])
        if len(pool) < per_class:
            raise ValueError(f'class {label} has {len(pool)} candidates, need {per_class}')
        chosen += [(label, pool[i]) for i in rng.choice(len(pool), size=per_class, replace=False)]
    return sorted(chosen)


def quantize_like_make_bin_files(x, scale, zero_point):
    """make_bin_files.py: np.array(dat / input_scale + input_zero_point, dtype=np.int8)."""
    return np.array(np.asarray(x, np.float32) / scale + zero_point, dtype=np.int8)


def bins_agreement(x, bins_q, scale, zero_point):
    """Agreement of our float features x with upstream's int8 bins: at the
    int8 level (x quantized by make_bin_files.py's rule) and in float against
    the dequantized bins, the latter only where int8 can represent x (above
    the range make_bin_files.py's cast wraps, below it saturates)."""
    x = np.asarray(x, np.float32).reshape(len(bins_q), -1)
    bins_q = np.asarray(bins_q, np.int8).reshape(len(x), -1)
    d = np.abs(quantize_like_make_bin_files(x, scale, zero_point).astype(np.int16) - bins_q.astype(np.int16))
    lo, hi = (-128 - zero_point) * scale, (127 - zero_point) * scale
    inside = (x >= lo) & (x <= hi)
    deq = np.float32(scale) * (bins_q.astype(np.float32) - zero_point)
    return {'elements': int(d.size), 'exact_elements': int((d == 0).sum()),
            'within_1_lsb_elements': int((d <= 1).sum()), 'max_abs_lsb': int(d.max()),
            'clips_all_exact': int((d == 0).all(axis=1).sum()),
            'clips_within_1_lsb': int((d <= 1).all(axis=1).sum()), 'clips': len(x),
            'int8_range': [lo, hi], 'elements_above_int8_range': int((x > hi).sum()),
            'elements_below_int8_range': int((x < lo).sum()),
            'max_abs_diff_in_range': float(np.abs(x - deq)[inside].max())}


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def check_archive(name):
    path = ARCHIVE_DIR / name
    _, size, want = ARCHIVES[name]
    if path.stat().st_size != size or sha(path) != want:
        raise SystemExit(f'FAIL: {path} does not match the pinned size/SHA256 {want}')
    return path


def fetch(names=tuple(ARCHIVES)):
    import urllib.request
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        url, path = ARCHIVES[name][0], ARCHIVE_DIR / name
        if not path.exists():
            part = path.with_suffix('.part')
            with urllib.request.urlopen(url, timeout=120) as r, open(part, 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.replace(path)
        check_archive(name)
        print(f'PASS: {path} matches the TFDS pin')


def mfcc_fn(dtype='float32'):
    """get_dataset.get_preprocess_audio_func, MFCC branch, is_training=False,
    as a graph function (upstream runs it inside tf.data.map). Upstream's
    pipeline is float32; float64 runs the same ops at double precision
    (Stage 3's feature-tolerance scale, pipeline_eval.py)."""
    import tensorflow as tf
    dtype = tf.as_dtype(dtype)

    @tf.function(input_signature=[tf.TensorSpec([None], tf.int16)])
    def mfcc(audio):
        wav = tf.cast(audio, dtype)
        wav = wav / tf.reduce_max(wav)   # upstream: max, not max |.|
        wav = tf.pad(wav, [[0, SAMPLE_RATE - tf.shape(wav)[-1]]])
        wav = tf.slice(tf.pad(wav, [[SHIFT_PADDING, SHIFT_PADDING]]), [SHIFT_OFFSET], [SAMPLE_RATE])
        stfts = tf.signal.stft(wav, frame_length=WINDOW_SAMPLES, frame_step=STRIDE_SAMPLES,
                               fft_length=None, window_fn=tf.signal.hann_window)
        spectrograms = tf.abs(stfts)
        mel_matrix = tf.signal.linear_to_mel_weight_matrix(MEL_BINS, stfts.shape[-1], SAMPLE_RATE,
                                                           LOWER_HZ, UPPER_HZ, dtype=dtype)
        mel = tf.tensordot(spectrograms, mel_matrix, 1)
        log_mel = tf.math.log(mel + LOG_OFFSET)
        mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :COEFFS]
        return tf.reshape(mfccs, [FRAMES, COEFFS, 1])

    def run(samples):
        x = mfcc(tf.constant(samples)).numpy()
        if not np.isfinite(x).all():
            raise SystemExit('FAIL: non-finite MFCC features')
        if dtype == tf.float64:
            return np.ascontiguousarray(x.reshape(1, FRAMES, COEFFS, 1).transpose(0, 3, 1, 2))
        return nhwc_to_nchw(x.astype(np.float32).reshape(1, FRAMES, COEFFS, 1))
    return run


def read_members(archive, wanted):
    """{normalized member path: bytes} for the wanted paths, one streaming pass."""
    out = {}
    with tarfile.open(archive, 'r:gz') as t:
        for m in t:
            p = os.path.normpath(m.name)
            if m.isfile() and p in wanted:
                out[p] = t.extractfile(m).read()
    if set(out) != set(wanted):
        raise SystemExit(f'FAIL: {len(set(wanted) - set(out))} wanted members missing from {archive}')
    return out


def kws01_clips():
    """The kws01 list rebuilt from the test archive: the first 1000 clips of
    TFDS's test read order, labels checked against upstream row for row.
    Writes their WAVs and the clip list; returns (kws01 rows, clip rows,
    decoded samples, WAVs in the archive). Needs no TensorFlow."""
    if sha(KWS01_LABELS) != KWS01_LABELS_SHA256:
        raise SystemExit(f'FAIL: {KWS01_LABELS} SHA256 does not match the pin')
    kws01 = parse_y_labels(KWS01_LABELS.read_text())
    if len(kws01) != KWS01_SIZE:
        raise SystemExit(f'FAIL: kws01 has {len(kws01)} rows, expected {KWS01_SIZE}')
    archive = check_archive(TEST_ARCHIVE)
    with tarfile.open(archive, 'r:gz') as t:
        paths = {tfds_example(m.name)[0]: os.path.normpath(m.name)
                 for m in t if m.isfile() and m.name.endswith('.wav')}
    order = tfds_read_order(list(paths))[:KWS01_SIZE]
    labels = [tfds_example(paths[k])[1] for k in order]
    mismatched = [i for i, (got, (_, want)) in enumerate(zip(labels, kws01)) if got != want]
    if mismatched:
        raise SystemExit(f'FAIL: rebuilt TFDS order disagrees with kws01 labels at {len(mismatched)} '
                         f'rows (first {mismatched[:5]})')
    data = read_members(archive, {paths[k] for k in order})

    WAV_DIR.mkdir(parents=True, exist_ok=True)
    rows, decoded = [], []
    for i, key in enumerate(order):
        raw = data[paths[key]]
        samples = decode_wav(raw)
        if len(samples) > SAMPLE_RATE:
            raise SystemExit(f'FAIL: {key} is longer than {SAMPLE_RATE} samples')
        (WAV_DIR / key).write_bytes(raw)
        decoded.append(samples)
        rows.append({'index': i, 'clip_id': key, 'archive_path': paths[key], 'label': labels[i],
                     'label_name': LABELS[labels[i]], 'kws01_name': kws01[i][0], 'samples': len(samples),
                     'wav_sha256': hashlib.sha256(raw).hexdigest()})
    with open(CLIPS, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return kws01, rows, decoded, len(paths)


def wav_list_sha256(rows):
    return hashlib.sha256(''.join(r['wav_sha256'] + '\n' for r in rows).encode()).hexdigest()


def test_corpus(mfcc, scale, zero_point):
    kws01, rows, decoded, archive_wavs = kws01_clips()
    labels = [r['label'] for r in rows]
    bins_files = [EEMBC_BINS / n for n, _ in kws01]
    if digest(bins_files) != EEMBC_BINS_SHA256:
        raise SystemExit(f'FAIL: {EEMBC_BINS} bins do not match the pinned digest')
    bins_q = np.stack([np.frombuffer(p.read_bytes(), np.int8) for p in bins_files])
    x = np.concatenate([mfcc(s) for s in decoded]).astype(np.float32)
    np.save(FEATURES, x)
    # NCHW (n,1,49,10) and upstream's NHWC (1,49,10,1) bins share element order
    return {'kws01_labels': {'upstream': f'mlcommons/tiny@{MLPERF_TINY_COMMIT}:benchmark/{KWS01_LABELS_UPSTREAM}',
                             'sha256': KWS01_LABELS_SHA256, 'rows': len(kws01)},
            'test_archive_wavs': archive_wavs,
            'tfds_read_order': {'salt': TFDS_SALT, 'shards': TFDS_SHARDS, 'interleave_cycle': TFDS_CYCLE,
                                'interleave_block': TFDS_BLOCK, 'labels_matching_kws01': KWS01_SIZE},
            'class_counts': {LABELS[k]: labels.count(k) for k in range(len(LABELS))},
            'features': {'path': str(FEATURES), 'sha256': sha(FEATURES), 'shape': list(x.shape),
                         'dtype': str(x.dtype), 'layout': 'NCHW', 'min': float(x.min()), 'max': float(x.max())},
            'clips': {'path': str(CLIPS), 'sha256': sha(CLIPS)},
            'wavs': {'dir': str(WAV_DIR), 'count': len(rows),
                     'list_sha256': wav_list_sha256(rows)},
            'eembc_bins_cross_check': {
                'source': f'eembc/energyrunner@{EEMBC_COMMIT}:datasets/kws01', 'digest_sha256': EEMBC_BINS_SHA256,
                'quantization': {'scale': scale, 'zero_point': zero_point,
                                 'rule': 'make_bin_files.py: np.array(x / scale + zero_point, dtype=np.int8)'},
                **bins_agreement(x, bins_q, scale, zero_point)}}


def calibration_set(mfcc):
    archive = check_archive(TRAIN_ARCHIVE)
    lists, wavs, background = {}, [], {}
    with tarfile.open(archive, 'r:gz') as t:
        for m in t:
            p = os.path.normpath(m.name)
            if not m.isfile():
                continue
            if p in ('validation_list.txt', 'testing_list.txt'):
                lists[p] = t.extractfile(m).read().decode('ascii').split()
            elif p.endswith('.wav'):
                wavs.append(p)
                if p.startswith(BACKGROUND + '/'):
                    background[p] = t.extractfile(m).read()
    train = train_split(wavs, lists['validation_list.txt'], lists['testing_list.txt'])
    candidates = {k: [] for k in range(len(LABELS))}
    segments = {}
    for p in train:
        if p.startswith(BACKGROUND + '/'):
            for start in background_segment_starts(len(decode_wav(background[p]))):
                key = f'{tfds_example(p)[0]}_{start}'
                segments[key] = (p, start)
                candidates[LABELS.index('silence')].append(key)
        else:
            candidates[tfds_example(p)[1]].append(p)
    chosen = select_calibration(candidates)
    data = read_members(archive, {k for _, k in chosen if k not in segments})

    CAL_DIR.mkdir(parents=True, exist_ok=True)
    rows, files = [], []
    for i, (label, key) in enumerate(chosen):
        if key in segments:
            p, start = segments[key]
            samples, source = decode_wav(background[p])[start:start + SAMPLE_RATE], p
        else:
            samples, source, start = decode_wav(data[key]), key, ''
        f = CAL_DIR / f'cal_{i:03d}.npy'
        np.save(f, mfcc(samples))
        files.append(f)
        rows.append({'index': i, 'label': label, 'label_name': LABELS[label], 'source': source,
                     'segment_start': start, 'npy_sha256': sha(f)})
    # rknn-toolkit2 resolves list entries relative to the list file's directory
    CAL_DATASET.write_text(''.join(f'{f.relative_to(CAL_DATASET.parent)}\n' for f in files))
    with open(CAL_CLIPS, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    held_out = set(lists['testing_list.txt'])
    if any(r['source'] in held_out for r in rows):
        raise SystemExit('FAIL: a calibration clip is on testing_list.txt')
    return {'split': 'train (TFDS: not on validation_list.txt / testing_list.txt; running_tap.wav excluded)',
            'per_class': CALIBRATION_PER_CLASS, 'seed': CALIBRATION_SEED,
            'selection': 'numpy RandomState(seed).choice per class over sorted candidates, class order',
            'candidates_per_class': {LABELS[k]: len(v) for k, v in candidates.items()},
            'count': len(rows), 'dataset': {'path': str(CAL_DATASET), 'sha256': sha(CAL_DATASET)},
            'clips': {'path': str(CAL_CLIPS), 'sha256': sha(CAL_CLIPS)},
            'npy_digest_sha256': digest(files), 'layout': 'NCHW (1, 1, 49, 10) per file',
            'test_archive_overlap': 0}


def features():
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')  # before import, as in prepare_kws export
    import tensorflow as tf
    export = json.loads(EXPORT_MANIFEST.read_text())
    scale, zero_point = export['input']['int8_scale'], export['input']['int8_zero_point']
    CORPUS.mkdir(parents=True, exist_ok=True)
    mfcc = mfcc_fn()
    test = test_corpus(mfcc, scale, zero_point)
    calibration = calibration_set(mfcc)
    from importlib.metadata import version
    manifest = {'archives': {n: {'url': u, 'size': s, 'sha256': h,
                                 'pin': 'tensorflow/datasets speech_commands checksums.tsv'}
                             for n, (u, s, h) in ARCHIVES.items()},
                'mfcc': {'pipeline': 'mlcommons/tiny get_dataset.py MFCC branch (is_training=False), '
                                     'TensorFlow graph function',
                         'sample_rate': SAMPLE_RATE, 'window_samples': WINDOW_SAMPLES,
                         'stride_samples': STRIDE_SAMPLES, 'mel_bins': MEL_BINS,
                         'mel_range_hz': [LOWER_HZ, UPPER_HZ], 'log_offset': LOG_OFFSET,
                         'coefficients': COEFFS, 'frames': FRAMES, 'normalization': 'x / reduce_max(x)'},
                'test': test, 'calibration': calibration, 'labels': list(LABELS),
                'tensorflow_version': tf.__version__, 'numpy_version': np.__version__,
                'tensorflow_cpu_package': version('tensorflow-cpu'),
                'tf_enable_onednn_opts': os.environ['TF_ENABLE_ONEDNN_OPTS']}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'features': test['features'], 'class_counts': test['class_counts'],
                      'eembc_bins_cross_check': test['eembc_bins_cross_check'],
                      'calibration': {k: calibration[k] for k in ('count', 'candidates_per_class')},
                      'manifest_sha256': sha(MANIFEST)}, indent=2))


def clips():
    """Stage 3 (rkbase, no TensorFlow): only the test archive's kws01 WAVs and
    clip list, which must reproduce Stage 2's pinned clip list and WAVs."""
    fetch([TEST_ARCHIVE])
    _, rows, _, _ = kws01_clips()
    got = {'clips_sha256': sha(CLIPS), 'wav_list_sha256': wav_list_sha256(rows)}
    if got != STAGE2_PINS:
        raise SystemExit(f'FAIL: kws01 clips {got} do not reproduce Stage 2 {STAGE2_PINS}')
    print(json.dumps({**got, 'clips': len(rows), 'wav_dir': str(WAV_DIR)}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', required=True, choices=['fetch', 'features', 'clips'])
    {'fetch': fetch, 'features': features, 'clips': clips}[p.parse_args().stage]()


if __name__ == '__main__':
    main()
