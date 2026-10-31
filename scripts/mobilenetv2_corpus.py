#!/usr/bin/env python3
"""ImageNetV2 corpus for the MobileNetV2 workload (issue #38): a fixed
1000-image evaluation subset and a disjoint int8 calibration subset, both
chosen by the committed rule below. RUN IN rkbase-convert (needs cv2).

Source: Hugging Face `vaishaal/ImageNetV2`, MIT, not gated, pinned to dataset
revision HF_REVISION, archive `imagenetv2-matched-frequency.tar.gz` pinned by
SHA256. Matched-frequency holds exactly 10 images for each of the 1000
ImageNet-1k classes; its directory names are the class indices, which is the
same label order MobileNetV2's 1000 logits use.

**Why preprocessed tensors and not JPEGs:** the board has no cv2 and no PIL,
only numpy, so it cannot decode images. As in KWS Stage 2, every input is
preprocessed on the host (scripts/prepare_mobilenetv2.preprocess: direct
224x224 INTER_LINEAR resize, BGR->RGB, ImageNet mean/std host-side, NCHW
float32) and shipped as arrays. Host and board therefore consume byte-identical
inputs, and the int8 calibration set sees exactly the tensors inference will
see -- which matters because mean/std are NOT folded into the RKNN graph.

**Selection rule (committed; no RNG, so it is reproducible from the archive
listing alone).** Within each class, members are sorted by filename:

- **evaluation:** rank EVAL_RANK (the first) of every class -> exactly 1000
  images, one per class, so the subset stays class-balanced like the parent
  matched-frequency set.
- **calibration:** rank CAL_RANK (the second) of every class whose index is a
  multiple of CAL_CLASS_STRIDE -> 200 images spread uniformly over the label
  space.

The two are disjoint by construction, since they take different ranks within a
class; `select` asserts it anyway and fails loudly rather than trusting the
argument.

  --stage select   verify the archive, choose both subsets, write the stacked
                   evaluation array, the per-image calibration .npy files and
                   dataset list, the CSVs, and a SHA256 manifest
"""
import argparse
import csv
import json
import tarfile
from pathlib import Path

import numpy as np

from benchmark import sha
from prepare_mobilenetv2 import preprocess

HF_REPO = 'vaishaal/ImageNetV2'
HF_REVISION = 'd626240be2538720e83103a0e1178d24aca8b12c'
ARCHIVE_NAME = 'imagenetv2-matched-frequency.tar.gz'
ARCHIVE_SHA256 = 'f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c'
ARCHIVE_URL = (f'https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{ARCHIVE_NAME}')

N_CLASSES = 1000
PER_CLASS = 10              # matched-frequency ships exactly this many per class
EVAL_RANK = 0               # per class, first filename in sort order
CAL_RANK = 1                # per class, second -> disjoint from the evaluation rank
CAL_CLASS_STRIDE = 5        # every 5th class -> 200 calibration images

CORPUS = Path('artifacts/imagenetv2')
ARCHIVE = CORPUS / ARCHIVE_NAME
EVAL_NPY = CORPUS / 'eval_inputs.npy'
EVAL_CSV = CORPUS / 'eval_images.csv'
CAL_DIR = CORPUS / 'calibration'
CAL_DATASET = CORPUS / 'calibration_dataset.txt'
CAL_CSV = CORPUS / 'calibration_images.csv'
MANIFEST = CORPUS / 'imagenetv2_manifest.json'


def class_members(names):
    """{class index: [member names sorted by basename]} from archive members.

    Accepts the archive's `<root>/<class>/<file>.jpeg` layout and ignores any
    non-image or directory entries.
    """
    by_class = {}
    for name in names:
        parts = name.split('/')
        if len(parts) < 2 or not name.lower().endswith(('.jpeg', '.jpg', '.png')):
            continue
        label = parts[-2]
        if not label.isdigit():
            continue
        by_class.setdefault(int(label), []).append(name)
    return {k: sorted(v, key=lambda n: n.split('/')[-1]) for k, v in sorted(by_class.items())}


def choose(by_class, rank, stride=1):
    """The committed rule: `rank` within each class, for classes on `stride`."""
    picked = []
    for label in sorted(by_class):
        if label % stride:
            continue
        pool = by_class[label]
        if len(pool) <= rank:
            raise SystemExit(f'FAIL: class {label} has {len(pool)} images, need rank {rank}')
        picked.append((label, pool[rank]))
    return picked


def select(_a):
    if sha(ARCHIVE) != ARCHIVE_SHA256:
        raise SystemExit(f'FAIL: {ARCHIVE} SHA256 {sha(ARCHIVE)} != pinned {ARCHIVE_SHA256}')
    import cv2

    with tarfile.open(ARCHIVE) as tar:
        by_class = class_members(tar.getnames())
        if len(by_class) != N_CLASSES:
            raise SystemExit(f'FAIL: {len(by_class)} classes in the archive, expected {N_CLASSES}')
        counts = {k: len(v) for k, v in by_class.items()}
        if set(counts.values()) != {PER_CLASS}:
            raise SystemExit(f'FAIL: matched-frequency should be {PER_CLASS}/class, got '
                             f'{sorted(set(counts.values()))}')

        ev = choose(by_class, EVAL_RANK)
        cal = choose(by_class, CAL_RANK, CAL_CLASS_STRIDE)
        overlap = {n for _, n in ev} & {n for _, n in cal}
        if overlap:
            raise SystemExit(f'FAIL: {len(overlap)} images in both subsets, e.g. {sorted(overlap)[:3]}')

        def decode(member):
            buf = np.frombuffer(tar.extractfile(member).read(), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                raise SystemExit(f'FAIL: could not decode {member}')
            return preprocess(img)

        CAL_DIR.mkdir(parents=True, exist_ok=True)
        stack = np.zeros((len(ev), 3, 224, 224), np.float32)
        ev_rows = []
        for i, (label, name) in enumerate(ev):
            stack[i] = decode(name)[0]
            ev_rows.append({'index': i, 'class': label, 'member': name})
        np.save(EVAL_NPY, stack)

        cal_rows, cal_files = [], []
        for label, name in cal:
            out = CAL_DIR / f'{label:04d}_{Path(name).stem}.npy'
            np.save(out, decode(name))
            cal_files.append(out)
            cal_rows.append({'class': label, 'member': name, 'npy': str(out)})

    for path, rows, fields in ((EVAL_CSV, ev_rows, ('index', 'class', 'member')),
                               (CAL_CSV, cal_rows, ('class', 'member', 'npy'))):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    # rknn-toolkit2 resolves dataset.txt entries relative to the LIST FILE's own
    # directory, not the working directory, so these must be relative to CORPUS.
    CAL_DATASET.write_text(''.join(f'{p.relative_to(CORPUS)}\n' for p in cal_files))

    manifest = {
        'source': {'huggingface_dataset': HF_REPO, 'revision': HF_REVISION,
                   'url': ARCHIVE_URL, 'archive': ARCHIVE_NAME,
                   'archive_sha256': ARCHIVE_SHA256, 'license': 'MIT', 'gated': False,
                   'variant': 'matched-frequency',
                   'note': 'ImageNetV2 accuracies run below ImageNet validation by design; '
                           'the comparisons that count are host vs board and fp16 vs int8'},
        'selection': {'rule': 'per class, members sorted by filename: evaluation takes rank '
                              f'{EVAL_RANK} of every class; calibration takes rank {CAL_RANK} '
                              f'of every class whose index is a multiple of {CAL_CLASS_STRIDE}',
                      'deterministic': 'no RNG; reproducible from the archive listing',
                      'disjoint': 'different rank within each class; asserted at build time',
                      'eval_count': len(ev_rows), 'calibration_count': len(cal_rows),
                      'per_class_in_archive': PER_CLASS, 'classes': len(by_class)},
        'preprocessing': 'scripts/prepare_mobilenetv2.preprocess (224x224 INTER_LINEAR, BGR->RGB, '
                         'ImageNet mean/std host-side, NCHW float32); the board has no cv2/PIL, '
                         'so inputs ship as tensors',
        'eval': {'npy': str(EVAL_NPY), 'sha256': sha(EVAL_NPY), 'shape': list(stack.shape),
                 'csv': str(EVAL_CSV), 'csv_sha256': sha(EVAL_CSV)},
        'calibration': {'dataset': str(CAL_DATASET), 'dataset_sha256': sha(CAL_DATASET),
                        'csv': str(CAL_CSV), 'csv_sha256': sha(CAL_CSV),
                        'count': len(cal_files), 'layout': 'NCHW (1, 3, 224, 224) per file'},
        'labels': 'archive directory index = ImageNet-1k class index = MobileNetV2 logit index',
        'numpy_version': np.__version__, 'opencv_version': cv2.__version__,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'eval': len(ev_rows), 'calibration': len(cal_rows),
                      'classes': len(by_class), 'eval_sha256': manifest['eval']['sha256']},
                     indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--stage', required=True, choices=('select',))
    a = p.parse_args()
    {'select': select}[a.stage](a)


if __name__ == '__main__':
    main()
