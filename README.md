# Automated Classification of Recyclables vs Organic Waste — TinyML

A complete, reproducible TinyML pipeline that classifies a camera image as
**recyclable** (class 0) or **organic** (class 1), built on **MobileNetV2 +
TensorFlow Lite (INT8)** and designed from the first line of code for
deployment to an **STM32U585** microcontroller.

The laptop application runs the exported INT8 .tflite model using OpenCV.
The STM32U585 roadmap targets the same model artifact; an on-device build,
validation, and measured device memory and latency are still required.

---

## TL;DR — run the demo

```bash
# 0. install
pip install -r requirements.txt

# 1. get + prepare + split the dataset (one-time)
python scripts/01_download_dataset.py     # Kaggle: techsash/waste-classification-data
python scripts/02_prepare_dataset.py      # remap O/R -> organic/recyclable, clean
python scripts/03_split_dataset.py        # 70/15/15 stratified split

# 2. train, export the INT8 model, evaluate
python scripts/train.py        --preset demo
python scripts/export_tflite.py --preset demo
python scripts/evaluate.py     --preset demo

# 3. LIVE DEMO
python scripts/webcam_infer.py --preset demo                 # webcam
python scripts/webcam_infer.py --preset demo --source clip.mp4  # or a video
python scripts/webcam_infer.py --preset demo --source can.jpg   # or one image
```

Or with `make`: `make setup && make data && make all PRESET=demo && make demo`.

---

## Dataset (decision made for you)

**Chosen: Kaggle "Waste Classification data" — `techsash/waste-classification-data`.**

Why this one, specifically:

- It is a **native binary** dataset — already split into **O**rganic and
  **R**ecyclable — which is exactly this project's task. No fragile multi-class
  re-bucketing.
- ~**25,000** RGB photos of real waste items on varied backgrounds — enough to
  train MobileNetV2 well, including the from-scratch low-alpha variant.
- **One-call reproducible** download via `kagglehub`; publicly hosted.
- Image quality and framing suit a 64–96 px MobileNetV2 input.

The recyclable side covers plastic, cans, paper, cardboard and glass; the
organic side covers food/produce waste and leaves — matching the project brief.
`scripts/02_prepare_dataset.py` remaps `R → recyclable (0)` and `O → organic (1)`
via `label_remap` in `config.yaml`, pools the dataset's own TRAIN/TEST folders,
and step 03 makes a fresh, seeded, stratified 70/15/15 split.

---

## Data leakage prevention: the dataset ships duplicates, so we dedup first

While building the split we discovered the Kaggle download contains the
**same images twice**: the archive has both a top-level `DATASET/TRAIN|TEST/`
tree and a nested `DATASET/DATASET/TRAIN|TEST/` mirror of it. Step 02 pools
*all* of these folders (by design — the dataset's own train/test split is not
useful to us, see above), so the pooled `data/processed/<class>/` ends up with
roughly **2× the unique images** (50,154 pooled vs. ~25,000 unique).

If you then do a naive random/stratified split on that pooled set, the *same
photo* (or a near-identical re-encode/crop of it) can land in **both train and
test** — silent data leakage that inflates test accuracy without you knowing.

**Fix implemented in `scripts/03_split_dataset.py`:**

1. **Exact duplicates** — MD5 hash of file bytes.
2. **Near duplicates** — a 64-bit perceptual hash (`ahash64`: grayscale, resize
   to 8×8, threshold against the mean) catches re-compressions, re-saves, and
   minor crops that have different bytes but are visually the same image.
3. Images that share an MD5 or perceptual hash are merged into a **cluster**
   via union-find.
4. **Whole clusters** (never individual images) are assigned to train/val/test,
   greedily balancing each split toward its target ratio (70/15/15). This
   keeps matching-hash clusters together within each class. This reduces
   leakage risk but cannot guarantee that all near duplicates or cross-class
   copies are identified.

Measured result on this dataset:

| class       | raw images | unique clusters | duplicate rate |
|-------------|-----------:|-----------------:|----------------:|
| recyclable  | 22,222     | 10,545           | 52.5%           |
| organic     | 27,932     | 13,458           | 51.8%           |

i.e. **roughly half of the pooled images are duplicates/near-duplicates of
another image in the pool** — without the clustering step, the reported test
accuracy would very likely have been inflated by leakage. Final split sizes:
train=35,108, val=7,524, test=7,522 images (clusters, not raw files, are what
is balanced — so split sizes are close to but not exactly 70/15/15 by file
count).

---

## The one real engineering decision: alpha, weights, and the 500 KB budget

The brief asks for MobileNetV2 at **alpha 0.1–0.2** with an **INT8 model under
500 KB**. There is a hard constraint behind that request worth stating plainly:

> **Keras ships ImageNet pretrained weights only for alpha ∈ {0.35, 0.5, 0.75,
> 1.0, 1.3, 1.4}. Below 0.35 there are no pretrained weights**, so alpha 0.1/0.2
> *must* be trained from scratch.

So this repo ships **two first-class presets** (select in `config.yaml` or with
`--preset`), letting you choose the right trade-off rather than pretending the
tension doesn't exist. **Exported file sizes are historical measurements; RAM arena values are estimates**
(INT8, int8 I/O, with preprocessing baked into the graph):

| preset   | alpha | input | weights            | params  | float32 | INT8 size | est. RAM arena |
|----------|-------|-------|--------------------|---------|---------|-----------|----------------|
| `demo`   | 0.35  | 96×96 | ImageNet (transfer)| 412,770 | 532.4 KB| **605.1 KB** ✅ measured | **258 KB** estimated |
| `deploy` | 0.20  | 64×64 | scratch            | 202,898 | 311.0 KB| **352.7 KB** ✅ measured | **138 KB** estimated |
| `nano`   | 0.10  | 64×64 | scratch            |  95,874 |    —    | **~210 KB** (projected, not exported) | ~90–110 KB |

How to read this:

- **`demo`** — the **fully trained, fully measured** build, and the one used
  for the live demo. Transfer learning gives the highest, most stable accuracy
  with the least training. At 605.1 KB it is *over* the conservative 500 KB
  target but appears to fit the STM32U585 resource budget (the U585 has **2 MB flash /
  786 KB SRAM**, est. arena 258 KB), but actual firmware and camera buffers must be validated on-device.
- **`deploy`** — the **literal-budget** design: **352.7 KB INT8 measured**
  (under 500 KB), alpha 0.2 exactly as requested, trained from scratch.
  **Training note:** in this run, the from-scratch `deploy` head did not break
  out of the majority-class baseline (~55.7% val accuracy) within a 25-epoch
  budget, even after raising lr_head to 0.005 and patience to 10 — loss and
  accuracy stayed completely flat (loss ≈ ln 2 = 0.693) for all 8+ epochs run.
  This is a known difficulty of training MobileNetV2 from random
  initialization (the original paper relies on large-batch RMSprop + LR
  warm-up over hundreds of epochs on ImageNet-scale compute). The 352.7 KB
  size **is** measured and valid — INT8 `.tflite` size is a function of the
  **graph and parameter count**, not the trained values — but its accuracy is
  **not** claimed as validated. See `docs/EXPECTED_RESULTS.md` for the full
  finding and recommended next steps (warm-up schedule, BN-aware init, or a
  longer scratch run).
- **`nano`** — smallest possible (~210 KB projected, not exported) if
  flash/RAM is extremely tight; same scratch-training caveat as `deploy`.

This dual-preset design is the headline talking point for the viva — see
`docs/PRESENTATION.md`, which has the question "why is your model 605 KB when you
said under 500 KB?" answered in full.

### Measured results (this run)

Trained on a seeded, **dedup-aware** 70/15/15 split (see "Data leakage" below).
Test set: 7,522 held-out images (3,332 recyclable / 4,190 organic).

| metric              | Keras float32 | INT8 `.tflite` |
|---------------------|---------------|----------------|
| Accuracy            | 92.29%        | **92.58%**     |
| Precision (macro)   | 92.10%        | 92.41%         |
| Recall (macro)      | 92.38%        | 92.62%         |
| F1 (macro)          | 92.22%        | 92.50%         |

INT8 quantization did **not** cost accuracy here — the INT8 model is
marginally *higher* (+0.29 pp), well within run-to-run noise. This is the
demonstration that post-training INT8 quantization with a representative
dataset preserves accuracy for this model/task.

Training took 8 epochs (head, frozen base, early-stopped) + 8 epochs
(fine-tune, top of base unfrozen from layer 100), best val_accuracy = **92.00%**
at fine-tune epoch 7. Curves: `logs/demo_a0.35_96px_imagenet_training.png`.

---

## Repository structure

```
recyclable-vs-organic-tinyml/
├── README.md                  this file
├── requirements.txt
├── config.yaml                single source of truth (presets, paths, hyperparams)
├── Makefile                   convenience targets
├── .gitignore
├── src/
│   ├── __init__.py            forces legacy Keras 2 (TFLite-Micro friendly)
│   ├── config.py              loads config.yaml, resolves the active preset
│   ├── utils.py               logging, seeding, image discovery
│   ├── data_pipeline.py       tf.data loaders + augmentation + INT8 calibration set
│   └── model.py               MobileNetV2 factory (preprocessing baked in)
├── scripts/
│   ├── 01_download_dataset.py kagglehub download -> data/raw
│   ├── 02_prepare_dataset.py  clean + LABEL REMAP -> data/processed/<class>/
│   ├── 03_split_dataset.py    stratified 70/15/15 -> data/splits/{train,val,test}/
│   ├── train.py               2-phase transfer / scratch, checkpoint, early stop, plots
│   ├── evaluate.py            accuracy / precision / recall / F1 / confusion matrix
│   ├── export_tflite.py       float32 + INT8 export, size + arena report
│   └── webcam_infer.py        real-time OpenCV demo (webcam / video / image)
├── docs/
│   ├── ARCHITECTURE.md        system + model + data-flow diagrams (Mermaid)
│   ├── DEPLOYMENT_STM32.md    full STM32U585 deployment roadmap
│   ├── EDGE_IMPULSE.md        Edge Impulse integration roadmap
│   ├── TESTING_PLAN.md        unit / integration / on-device test plan
│   ├── EXPECTED_RESULTS.md    target metrics + how to read them
│   ├── TROUBLESHOOTING.md     common errors and fixes
│   └── PRESENTATION.md        5-min script, demo workflow, Q&A with answers
├── data/    (generated)       raw / processed / splits
├── models/  (generated)       .keras checkpoints + .tflite artifacts
└── logs/    (generated)       training curves, reports, confusion matrices, logs
```

---

## Why design choices are "embedded-first"

- **Preprocessing is baked into the model graph** (`Rescaling` to [-1, 1]). The
  exported `.tflite` consumes **raw 0–255 pixels**, so on the MCU you feed the
  camera buffer directly — no host-side float math, no train/deploy preprocessing
  drift. The webcam app feeds raw pixels the same way.
- **Builtin ops only** — no Lambda / custom ops, so the graph stays inside the
  TFLite-Micro builtin operator set used by STM32Cube.AI / Edge Impulse.
- **Full INT8** (weights + activations + I/O) — 4× smaller than float32 and the
  only format the Cortex-M33 runs efficiently.
- **Legacy Keras 2** pinned — the converter path Edge Impulse and TFLite-Micro
  tooling expect.

See `docs/DEPLOYMENT_STM32.md` and `docs/EDGE_IMPULSE.md` for the two deployment
paths (STM32Cube.AI / TFLite-Micro, and Edge Impulse).

---

## Reproducibility

Everything is seeded (`train.seed` in `config.yaml`, default 42): the split,
shuffling, and TF ops. Re-running the pipeline on another machine yields the
same splits and near-identical metrics.
