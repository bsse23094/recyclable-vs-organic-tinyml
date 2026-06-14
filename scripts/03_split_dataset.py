#!/usr/bin/env python3
"""
scripts/03_split_dataset.py  --  Dedup-aware, stratified train / val / test split.

Reads  data/processed/<class>/*.jpg
Writes data/splits/{train,val,test}/<class>/*.jpg

Why dedup matters here:
  The source Kaggle dataset (techsash/waste-classification-data) ships its own
  TRAIN/ and TEST/ folders, and step 02 pools BOTH into data/processed/. In
  practice the same photo (sometimes re-saved/re-compressed) appears more than
  once across those folders. If we split naively by filename, near-identical
  copies of the same photo can land in different splits -- the model then gets
  evaluated on images it has effectively already seen during training (data
  leakage), which inflates val/test accuracy.

  To prevent this we group images into near-duplicate clusters using a
  perceptual hash (8x8 average-hash on the grayscale image, 64 bits) combined
  with an exact content hash (MD5). Two images land in the same cluster if
  either hash matches. Whole clusters -- never individual images -- are then
  assigned to train/val/test, so no near-duplicate of a training image can
  appear in val or test.

Usage:
  python scripts/03_split_dataset.py
"""
import hashlib
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from src.config import load_config
from src.utils import get_logger, list_images


def md5sum(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ahash64(path: str) -> int:
    """64-bit average-hash: robust to recompression / minor resaving."""
    with Image.open(path) as im:
        im = im.convert("L").resize((8, 8), Image.LANCZOS)
        arr = np.asarray(im, dtype=np.float64)
    bits = (arr > arr.mean()).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def union_find_groups(n, pairs):
    """Tiny union-find: pairs is an iterable of (i, j) indices to merge."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, j in pairs:
        union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def cluster_files(files, log, cls):
    """Group files into near-duplicate clusters via md5 + ahash equality."""
    md5_buckets = {}
    ahash_buckets = {}
    for i, path in enumerate(files):
        md5_buckets.setdefault(md5sum(path), []).append(i)
        ahash_buckets.setdefault(ahash64(path), []).append(i)

    pairs = []
    for bucket in md5_buckets.values():
        for j in bucket[1:]:
            pairs.append((bucket[0], j))
    for bucket in ahash_buckets.values():
        for j in bucket[1:]:
            pairs.append((bucket[0], j))

    groups = union_find_groups(len(files), pairs)
    n_dupe_groups = sum(1 for g in groups if len(g) > 1)
    n_dupe_images = sum(len(g) for g in groups if len(g) > 1)
    log.info(
        "  %-11s : %d images -> %d clusters (%d clusters / %d images are duplicates)",
        cls, len(files), len(groups), n_dupe_groups, n_dupe_images,
    )
    return groups


def assign_groups_to_splits(groups, file_count, ratios, rng):
    """Greedily assign whole clusters to splits to hit target counts per split."""
    targets = {k: file_count * r for k, r in ratios.items()}
    counts = {k: 0 for k in ratios}
    order = list(range(len(groups)))
    rng.shuffle(order)
    # Largest clusters first so big duplicate groups don't blow the ratios near the end.
    order.sort(key=lambda i: -len(groups[i]))

    assignment = {"train": [], "val": [], "test": []}
    for i in order:
        # pick the split that is furthest below its target (relative to size)
        split = min(ratios, key=lambda k: counts[k] - targets[k])
        assignment[split].append(groups[i])
        counts[split] += len(groups[i])
    return assignment, counts


def main():
    cfg = load_config()
    log = get_logger("split", cfg.abspath(cfg.logs_dir))
    rng = random.Random(cfg.seed)

    proc = cfg.abspath(cfg.processed_dir)
    splits_dir = cfg.abspath(cfg.splits_dir)
    r = cfg.split_ratios
    assert abs(r["train"] + r["val"] + r["test"] - 1.0) < 1e-6, "ratios must sum to 1"

    # clean previous splits
    if os.path.isdir(splits_dir):
        shutil.rmtree(splits_dir)
    for split in ("train", "val", "test"):
        for cls in cfg.classes:
            os.makedirs(os.path.join(splits_dir, split, cls), exist_ok=True)

    grand = {"train": 0, "val": 0, "test": 0}
    for cls in cfg.classes:
        files = list_images(os.path.join(proc, cls))
        if not files:
            log.error("No images for class '%s' in %s. Run step 02 first.", cls, proc)
            sys.exit(1)

        groups = cluster_files(files, log, cls)
        assignment, counts = assign_groups_to_splits(groups, len(files), r, rng)

        for split, grp_list in assignment.items():
            for grp in grp_list:
                for idx in grp:
                    src = files[idx]
                    dst = os.path.join(splits_dir, split, cls, os.path.basename(src))
                    shutil.copy2(src, dst)
            grand[split] += counts[split]
            log.info("  %-11s %-5s : %d images (%d clusters)",
                     cls, split, counts[split], len(grp_list))

    log.info("Split complete -> %s", splits_dir)
    log.info("Totals: train=%d  val=%d  test=%d", grand["train"], grand["val"], grand["test"])
    log.info("Next: python scripts/train.py")


if __name__ == "__main__":
    main()
