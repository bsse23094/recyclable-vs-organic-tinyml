#!/usr/bin/env python3
"""
scripts/02_prepare_dataset.py  --  Clean, pool, and LABEL-REMAP the raw dataset.

What it does:
  1. Recursively finds every class folder in data/raw (named O/R or
     Organic/Recyclable, in any nesting -- the Kaggle zip has TRAIN/ and TEST/
     subfolders which we intentionally pool, because step 03 makes its own split).
  2. Applies the label remap from config.yaml:
        R / RECYCLABLE -> recyclable   (class index 0)
        O / ORGANIC    -> organic      (class index 1)
  3. Verifies each image is readable & non-corrupt, then copies it into
     data/processed/<class>/ with a unique name.
  4. Optionally caps images per class (cfg.max_per_class) for fast demo runs.

Usage:
  python scripts/02_prepare_dataset.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.utils import get_logger, list_images

from PIL import Image  # Pillow ships with tensorflow; also pinned in requirements


def find_class_folders(root, remap):
    """Walk `root`; return dict {our_class_name: [list of source folders]}."""
    found = {}
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            key = d.strip().upper()
            if key in remap:
                cls = remap[key]
                found.setdefault(cls, []).append(os.path.join(dirpath, d))
    return found


def main():
    cfg = load_config()
    log = get_logger("prepare", cfg.abspath(cfg.logs_dir))
    raw_dir = cfg.abspath(cfg.raw_dir)
    out_dir = cfg.abspath(cfg.processed_dir)

    if not os.path.isdir(raw_dir):
        log.error("Raw dir %s missing. Run 01_download_dataset.py first.", raw_dir)
        sys.exit(1)

    folders = find_class_folders(raw_dir, cfg.label_remap)
    if not folders:
        log.error("No class folders (O/R/Organic/Recyclable) found under %s", raw_dir)
        sys.exit(1)

    for cls in cfg.classes:
        os.makedirs(os.path.join(out_dir, cls), exist_ok=True)

    cap = cfg.max_per_class
    totals = {}
    for cls in cfg.classes:
        srcs = folders.get(cls, [])
        log.info("Class '%s': %d source folder(s): %s", cls, len(srcs),
                 [os.path.relpath(s, raw_dir) for s in srcs])
        kept, bad, idx = 0, 0, 0
        for src in srcs:
            for path in list_images(src):
                if cap and kept >= cap:
                    break
                try:
                    with Image.open(path) as im:
                        im.verify()                 # corrupt-file guard
                    ext = os.path.splitext(path)[1].lower()
                    dst = os.path.join(out_dir, cls, f"{cls}_{idx:06d}{ext}")
                    # copy via PIL re-save to guarantee RGB + valid JPEG/PNG
                    with Image.open(path) as im:
                        im.convert("RGB").save(dst)
                    kept += 1
                    idx += 1
                except Exception as e:
                    bad += 1
                    log.debug("Skipping unreadable %s (%s)", path, e)
            if cap and kept >= cap:
                break
        totals[cls] = kept
        log.info("  -> kept %d images (%d skipped as corrupt)", kept, bad)

    log.info("Processed dataset ready in %s", out_dir)
    for cls, n in totals.items():
        log.info("  %-11s = %d images", cls, n)
    log.info("Next: python scripts/03_split_dataset.py")


if __name__ == "__main__":
    main()
