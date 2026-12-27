# Results

This document records the **desktop results and memory estimates** from a full run of this
pipeline (download → dedup-aware split → train → export → evaluate), how to
read the artifacts each script produces, and what counts as a "passing" model
for the presentation.

> **Framing for the presentation:** every number below — sizes, arena
> estimate, *and* accuracy — comes from a real run of this exact code on the
> full `techsash/waste-classification-data` dataset (35,108 train / 7,524 val
> / 7,522 test images), after grouping matching MD5 or 64-bit average hashes within each class; this does not establish absence of all near-duplicates or cross-label leakage (see README, "Data leakage prevention").
> `deploy`/`nano` sizes are also measured (size depends only on the model
> graph/parameter count), but their **accuracy was not validated** — see
> Section 2.

---

## 1. Model size (measured) and RAM (estimated)

Produced by `scripts/export_tflite.py`, which builds the real `build_model`
graph, converts to INT8 with int8 I/O, and measures the `.tflite` on disk.

| preset   | alpha | input | weights             | params  | float32   | INT8 size      | est. RAM arena  |
|----------|-------|-------|---------------------|---------|-----------|-----------------|------------------|
| `demo`   | 0.35  | 96×96 | ImageNet (transfer) | 412,770 | 532.4 KB  | **605.1 KB** ✅ | **258 KB** ✅    |
| `deploy` | 0.20  | 64×64 | scratch             | 202,898 | 311.0 KB  | **352.7 KB** ✅ | **138 KB** ✅    |
| `nano`   | 0.10  | 64×64 | scratch             |  95,874 |    —      | ~210 KB (not exported) | ~90–110 KB |

STM32U585 budget for context: **2 MB flash, 786 KB SRAM**. The recorded desktop export sizes and approximate arena estimates are below these limits; the JSON flags compare only those values against the nominal budgets. Actual generated firmware size, target runtime scratch space, camera buffers, stack and peak RAM must be measured on hardware. The demo exceeds 500 KB; deploy is recorded at 352.7 KB but did not converge.

---

## 2. Accuracy (measured)

### `demo` — validated end-to-end ✅

Test set: 7,522 held-out images (3,332 recyclable / 4,190 organic), held out
via the within-class hash-grouped split described above. Distinct hashes and cross-class duplicates are not ruled out by this method.

| metric              | Keras float32 | INT8 `.tflite` |
|---------------------|---------------|----------------|
| Accuracy            | **92.29%**    | **92.58%**     |
| Precision (macro)   | 92.10%        | 92.41%         |
| Recall (macro)      | 92.38%        | 92.62%         |
| F1 (macro)          | 92.22%        | 92.50%         |

(`logs/demo_a0.35_96px_imagenet_keras_report.txt`,
`logs/demo_a0.35_96px_imagenet_int8_tflite_report.txt`)

Training: 8 epochs phase 1 (head, base frozen, early-stopped) + 8 epochs
phase 2 (fine-tune, base unfrozen from layer 100). Best val_accuracy = 92.00%
at fine-tune epoch 7. Curves:
`logs/demo_a0.35_96px_imagenet_training.png`.

**INT8 quantization did not cost accuracy** — the INT8 model is +0.29pp
*above* the float32 model, well within run-to-run noise. This is the
demonstration that post-training INT8 quantization with a representative
dataset preserves accuracy for this model/task. Acceptance bar from
`TESTING_PLAN.md` (demo ≥ 90%) is **cleared**.

### `deploy` / `nano` — sizes measured, accuracy NOT validated ⚠️

The `deploy` preset (MobileNetV2 alpha=0.20, 64×64, trained from scratch — no
ImageNet weights exist below alpha 0.35) was trained for up to 25 epochs with
`lr_head=0.005`, `early_stopping_patience=10`, `reduce_lr_patience=5`. Across
two separate training runs (one at the default lr_head=0.001/15 epochs, one at
the tuned lr_head=0.005/25 epochs), **training accuracy and loss remained
completely flat** at the majority-class baseline:

```
accuracy: 0.5569  val_accuracy: 0.5569  loss: ~0.6869  (≈ ln 2)
```

for every epoch observed (9 epochs in the second run, epochs 0–8, including
after ReduceLROnPlateau dropped the LR to 0.0025 at epoch 6). 0.5569 is exactly
the proportion of "organic" images in the training set — i.e. the network
learned to predict a single class and never moved off it.

Running `scripts/evaluate.py --preset deploy` (Keras) and again with
`--tflite models/deploy_a0.2_64px_scratch_int8.tflite` on the held-out test set
confirms this collapse is total, not a near-miss:

| metric              | Keras float32 | INT8 `.tflite` |
|---------------------|---------------|----------------|
| Accuracy            | 55.70%        | 55.70%         |
| Precision (macro)   | 27.85%        | 27.85%         |
| Recall (macro)      | 50.00%        | 50.00%         |
| F1 (macro)          | 35.78%        | 35.78%         |

The classification report shows `recyclable` precision/recall/F1 = 0.0000 and
`organic` recall = 1.0000 — the model predicts **"organic" for every one of the
7,522 test images**, with zero recyclable images ever classified correctly.
INT8 and float32 are identical because quantizing a constant-output model
changes nothing. (`logs/deploy_a0.2_64px_scratch_keras_report.txt`,
`logs/deploy_a0.2_64px_scratch_int8_tflite_report.txt`)

This is a known failure mode of training MobileNetV2 **from random
initialization**: the original MobileNetV2 paper trains with large-batch
RMSprop and an LR warm-up over hundreds of epochs at ImageNet scale. A 25-epoch
budget with Adam and no warm-up was not enough to break symmetry here. The
**352.7 KB INT8 size for `deploy` is real and measured** (it depends only on
the graph/parameter count, exported from the architecture regardless of
trained weight values) — but **no accuracy number for `deploy`/`nano` is
claimed**, and the `_best.keras` checkpoint for `deploy` should not be used for
the demo.

**Recommendation:** present `demo` as the validated, recommended build. If
asked about `deploy`, be candid: the size budget is met and measured, but
scratch-training convergence is a known open issue documented here for future
work (candidates: LR warm-up schedule, smaller batch size, BN-aware/He
initialization, or many more epochs).

---

## 3. What each script writes, and how to read it

### `scripts/train.py`
- `models/<model_stub>_best.keras` — best checkpoint by val accuracy.
- `models/<model_stub>_final.keras` — final epoch's weights.
- `logs/<model_stub>_history.csv` — per-epoch loss/accuracy (CSVLogger).
- `logs/<model_stub>_training.png` — accuracy and loss curves.

How to read `*_training.png`: train and val accuracy should both rise and sit
**close together**. A large train-minus-val gap = overfitting (augmentation
and EarlyStopping are already in place to fight it). Val loss should trend
down then flatten — EarlyStopping restores the best epoch automatically. (For
`demo`, this is exactly what happens. For `deploy`, both lines are flat —
that is the non-convergence signature described above.)

### `scripts/export_tflite.py`
- `models/<model_stub>_float32.tflite` — reference float model.
- `models/<model_stub>_int8.tflite` — **the intended shared artifact** for desktop inference and later STM32 import.
- `models/<model_stub>_export.json` — sizes in KB, arena estimate, U585 fit
  check (`flash_fits_U585`, `ram_fits_U585` booleans).

How to read it: confirm `*_int8.tflite` matches the size table above and that
the JSON size/arena flags are true. The arena value is a heuristic (two largest intermediate tensors plus 10 KB), not a hardware measurement. Use the flags as a preliminary budget check; verify full flash and RAM on the target.

### `scripts/evaluate.py`
- Prints accuracy, precision, recall, F1 to the console.
- `logs/<model_stub>_<keras|int8_tflite>_report.txt` — the same metrics saved.
- `logs/<model_stub>_<keras|int8_tflite>_confusion.png` — 2×2 matrix.

Run it twice to make the headline point:
```bash
python scripts/evaluate.py --preset demo            # Keras float model
python scripts/evaluate.py --preset demo --tflite   # INT8 .tflite model
```
The two numbers being within ~1–2% **is** the demonstration that quantization
preserved accuracy — and for `demo` they are essentially identical (92.29% vs
92.58%).

How to read the confusion matrix (rows = true, cols = predicted, order
`[recyclable, organic]`):
- Top-left = recyclables correctly called recyclable.
- Bottom-right = organics correctly called organic.
- Top-right = recyclable misread as organic (false organic).
- Bottom-left = organic misread as recyclable (false recyclable).
A good model is bright on the diagonal. If one row is empty, the model is
predicting a single class — investigate before presenting. (This is exactly
what the `deploy` confusion matrix would show — see Section 2.)

---

## 4. Live demo (`scripts/webcam_infer.py`)

Expect **~15–30 FPS** on a laptop CPU for `demo`, higher for `deploy`/`nano`
(64×64 is cheaper). The overlay shows predicted label, confidence, FPS, and a
latency bar. Per-frame INT8 inference is on the order of **2–5 ms**; the rest
of the frame time is camera capture and drawing.

Confidence reading: hold a clear item (a bottle, a banana) and expect
**>0.85** confidence. Ambiguous or cluttered frames legitimately sit lower —
that is honest model behavior, not a bug. If you have no webcam at the venue,
run on a still image or a short clip (`--source <path>`), which is why those
modes exist.

---

## 5. One-line summary for the slide

> MobileNetV2-0.35 @ 96×96, INT8 = **605.1 KB** (measured), **92.6%** test
> accuracy (INT8, vs 92.3% float32 — quantization cost ≈ 0%), arena **258 KB**
> (estimated offline), below the nominal SRAM budget; actual board fit is unverified. A
> **352.7 KB** `deploy` preset meets the strict <500 KB budget if required
> (size measured; scratch-training accuracy not yet validated — documented as
> future work).
