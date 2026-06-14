#!/usr/bin/env python3
"""
scripts/01_download_dataset.py  --  Download the raw waste-classification dataset.

Dataset: Kaggle "Waste Classification data" (techsash/waste-classification-data)
  ~25,000 images, already organised as Organic (O) vs Recyclable (R).
  Chosen because it is a *native binary* recyclable-vs-organic set, publicly
  hosted, reproducible via one API call, and clean enough for MobileNetV2.

Auth: requires Kaggle credentials once.
  1. kaggle.com -> Account -> "Create New API Token" -> downloads kaggle.json
  2. mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
     (or set env vars KAGGLE_USERNAME / KAGGLE_KEY)

Usage:
  python scripts/01_download_dataset.py
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config
from src.utils import get_logger


def main():
    cfg = load_config()
    log = get_logger("download", cfg.abspath(cfg.logs_dir))
    raw_dir = cfg.abspath(cfg.raw_dir)
    os.makedirs(raw_dir, exist_ok=True)

    try:
        import kagglehub
    except ImportError:
        log.error("kagglehub not installed. Run: pip install kagglehub")
        sys.exit(1)

    log.info("Downloading '%s' via kagglehub ...", cfg.kaggle_slug)
    try:
        cache_path = kagglehub.dataset_download(cfg.kaggle_slug)
    except Exception as e:
        log.error("Download failed: %s", e)
        log.error("Check your Kaggle credentials (~/.kaggle/kaggle.json).")
        log.error("Manual fallback: download the dataset zip from "
                  "https://www.kaggle.com/datasets/%s and unzip into %s",
                  cfg.kaggle_slug, raw_dir)
        sys.exit(1)

    log.info("Downloaded to cache: %s", cache_path)

    # Mirror the cache into our repo-local data/raw for full reproducibility.
    marker = os.path.join(raw_dir, ".downloaded")
    if os.path.exists(marker):
        log.info("data/raw already populated; skipping copy.")
    else:
        log.info("Copying dataset into %s (this can take a minute) ...", raw_dir)
        for item in os.listdir(cache_path):
            s = os.path.join(cache_path, item)
            d = os.path.join(raw_dir, item)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
        open(marker, "w").write("ok\n")

    log.info("Done. Next: python scripts/02_prepare_dataset.py")


if __name__ == "__main__":
    main()
