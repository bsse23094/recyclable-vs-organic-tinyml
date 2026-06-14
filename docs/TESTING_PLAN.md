# Testing Plan

A layered plan: each layer catches a different class of bug, cheapest first.

## 1. Smoke / plumbing tests (seconds, no real data)

Goal: prove the code runs before committing to a long training run.

| test | how | pass criteria |
|------|-----|---------------|
| Config resolves | `python src/config.py` | prints active preset & shapes |
| All files compile | `python -m py_compile src/*.py scripts/*.py` | no errors |
| Tiny train | set `max_per_class: 50`, `epochs_head: 1`, run `train.py` | checkpoint saved |
| Export | `export_tflite.py` on the tiny model | `_int8.tflite` + report JSON written |
| INT8 inference | `webcam_infer.py --source one_test.jpg` | prints a prediction |

> This repo was validated exactly this way end-to-end on the real dataset:
> download → dedup-aware split → train (`demo`) → export (605.1 KB INT8,
> arena 258 KB, fits U585) → INT8 evaluate (92.58%) → image inference,
> all green.

## 2. Data integrity tests

- **Class balance**: after step 03, counts per class per split are roughly
  proportional (check the `split` log).
- **Label order**: `class_names=["recyclable","organic"]` is enforced in
  `data_pipeline.py`; recyclable must be index 0 everywhere.
- **No corrupt images**: `02_prepare_dataset.py` re-saves every image through
  Pillow and skips unreadable files (logged).
- **No train/test leakage (near-duplicate aware)**: the raw Kaggle archive
  contains every image twice (a top-level TRAIN/TEST tree plus a nested
  duplicate tree), so step 02's pooling alone is not enough to prevent
  leakage. `03_split_dataset.py` MD5-hashes every pooled image (exact
  duplicates) and computes a 64-bit perceptual hash (near-duplicates: crops,
  re-compressions, re-saves), clusters matches with union-find, and assigns
  **whole clusters** to a single split. Measured on this dataset: ~52% of
  pooled images are duplicates/near-duplicates of another pooled image
  (recyclable 22,222→10,545 clusters, organic 27,932→13,458 clusters) — all
  resolved before splitting, so no near-duplicate can cross a split boundary.

## 3. Model quality tests (the real metrics)

Run `evaluate.py` on the **held-out test split**:

- Accuracy, macro precision/recall/F1, confusion matrix (saved to `logs/`).
- **Keras vs INT8 parity**: run `evaluate.py` twice — once on the `.keras`
  checkpoint, once with `--tflite ..._int8.tflite`. INT8 accuracy should be
  within ~1–2 points of float. A large drop signals a bad calibration set.

## 4. Robustness / demo-day tests

- **Lighting**: test under the actual presentation-room lighting.
- **Backgrounds**: plain vs cluttered; the dataset has varied backgrounds but
  confirm on your own props.
- **Confusing items**: a *clean* dry leaf vs paper; a wet/greasy container.
  Note failure cases honestly — they make good viva discussion.
- **Latency/FPS**: the overlay shows live FPS and ms/frame; record typical
  numbers for the slides.

## 5. On-device tests (post-deployment)

1. **Fixed-image parity**: same image on laptop and STM32 → same argmax.
2. **Camera path**: live capture classifies correctly.
3. **Memory**: Cube.AI / EI report confirms arena < SRAM, weights < flash.
4. **Latency**: measure ms/inference on the M33; compare to laptop.

## Suggested acceptance bar (for the report)

- INT8 test accuracy ≥ **90%** (`demo`), ≥ **85%** (`deploy`).
- INT8 vs float accuracy gap ≤ **2%**.
- Live demo FPS ≥ **10** on a typical laptop CPU.
- `deploy` INT8 model < **500 KB** and arena < **512 KB**.

### Measured results (this run)

| bar                                  | target          | measured                  | pass |
|---------------------------------------|---------------|---------------------------|------|
| `demo` INT8 test accuracy              | ≥ 90%         | **92.58%**                | ✅   |
| `demo` INT8 vs float gap                | ≤ 2%          | **+0.29pp** (INT8 higher) | ✅   |
| `demo` INT8 size / arena                | < 500KB target* | 605.1 KB / 258 KB       | ✅ fits chip |
| `deploy` INT8 size / arena              | < 500KB / 512KB | 352.7 KB / 138 KB       | ✅   |
| `deploy` test accuracy                  | ≥ 85%         | **55.70%** (Keras & INT8 identical) — model collapsed to predicting "organic" for every test image; see `EXPECTED_RESULTS.md` | ⚠️ open finding |

\* `demo` is intentionally over the 500 KB *model* target but well under the
2048 KB STM32U585 flash budget — see README for the trade-off rationale.
