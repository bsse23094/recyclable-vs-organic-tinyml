# Troubleshooting

Common errors you might hit running this repo, and the exact fix for each. They
are ordered roughly by how likely they are to bite you the night before a demo.

---

## A. Environment / install

### `ImportError` or INT8 converter crashes mentioning Keras 3
**Symptom:** TFLite conversion fails with shape/spec errors, or the model object
behaves strangely, on TensorFlow 2.16+.
**Cause:** TF 2.16+ defaults to **Keras 3**, whose serialization breaks the INT8
converter path and is not TFLite-Micro / Edge-Impulse friendly.
**Fix:** this repo already forces legacy Keras 2 — `src/__init__.py` sets
`TF_USE_LEGACY_KERAS=1` **before** TensorFlow is imported, and `requirements.txt`
pins `tf-keras==2.18.0`. So: (1) always import from the `src` package (the
scripts do), and (2) if you import TF in a fresh notebook, set the env var
*first*:
```python
import os; os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf   # only after the line above
```
Verify: `python -c "import src; import tensorflow as tf; print(tf.keras.__version__)"`
should print a `2.x` Keras version.

### `pip install` fails with "externally-managed-environment"
**Fix:** use a virtualenv (`python -m venv .venv && source .venv/bin/activate`)
or, in a sandbox, `pip install -r requirements.txt --break-system-packages`.

### TensorFlow won't install / wheel not found
**Fix:** the pin is `tensorflow-cpu==2.18.1` (CPU build — no GPU needed for this
model). Use Python 3.10–3.12. On Apple Silicon, `tensorflow-cpu` works; you do
not need `tensorflow-macos` for this project.

---

## B. Dataset

### `kagglehub` download fails / 401 / 403
**Cause:** Kaggle needs credentials.
**Fix:** create a Kaggle API token (Kaggle → Account → "Create New Token"),
save it as `~/.kaggle/kaggle.json`, then `chmod 600 ~/.kaggle/kaggle.json`. Re-run
`python scripts/01_download_dataset.py`. If the venue has no internet, download
the dataset beforehand and copy it into `data/raw/` so step 02 can find it.

### Step 02 says "no class folders found"
**Cause:** the extracted dataset's folder layout differs from what the walker
expects (it looks for `O` and `R` directories anywhere under `data/raw`).
**Fix:** check the actual layout with `find data/raw -maxdepth 3 -type d`. The
remap keys live in `config.yaml → label_remap` (`O → organic`, `R → recyclable`).
If the folders are named differently, edit those keys to match — no code change
needed.

### "Corrupt image" warnings during prepare
**Expected.** `02_prepare_dataset.py` deliberately opens every image with Pillow,
skips unreadable ones, and re-saves the rest as clean RGB. A handful of skips on
a 25k-image set is normal and is logged, not fatal.

### Training is extremely slow
**Cause:** full ~25k images on CPU.
**Fix:** set `max_per_class` in `config.yaml` to cap images per class (e.g.
3000–5000) for a fast demo-quality run. Step 02 honors it. Smaller `deploy`/
`nano` presets at 64×64 also train much faster than `demo` at 96×96.

---

## C. Training

### Val accuracy stuck at ~0.50 (coin flip)
**Checklist:**
1. Confirm class order is `[recyclable, organic]` everywhere — the pipeline
   enforces it, but a manually edited split can break it.
2. Confirm both class folders actually contain images post-split
   (`ls data/splits/train/*`).
3. For scratch presets, give it enough epochs — from-scratch needs more than
   transfer. Raise `epochs` in the preset.
4. Lower the learning rate if loss is `nan` or oscillating.

### Overfitting (train acc ≫ val acc)
Augmentation, EarlyStopping, and ReduceLROnPlateau are already configured. If the
gap is still large: increase augmentation strength in `config.yaml`, reduce
epochs, or cap `max_per_class` lower so classes stay balanced.

### `train.py` can't find pretrained weights for alpha 0.1/0.2
**Not a bug — by design.** Keras has **no** ImageNet weights below alpha 0.35,
so `deploy`/`nano` train **from scratch** (the code already selects scratch mode
for them). Only `demo` (alpha 0.35) uses ImageNet transfer. See README's
alpha/weights section.

---

## D. Export / quantization

### INT8 accuracy collapses (predicts one class, or drops 10%+)
**Cause:** bad INT8 calibration — the representative dataset didn't see a
realistic spread of pixels.
**Fix:** ensure `representative_dataset_gen` in `src/data_pipeline.py` is drawing
from the **train** split with enough samples (a few hundred). Because
preprocessing (Rescaling) is **baked into the graph**, the representative data
must be **raw 0–255 pixels** — do not pre-divide by 255, or calibration ranges
will be wrong. The repo already feeds raw pixels; only an edit would break this.

### Converter complains about unsupported ops
**Cause:** an op outside the TFLite-Micro builtin set crept in.
**Fix:** the model intentionally uses only builtin ops (Conv/DWConv, GAP, Dense,
Rescaling). If you added layers, keep them within the TFLM builtin operator set.

### Exported INT8 size differs from the README table
A small difference is fine across TF patch versions. A *large* difference means a
different alpha/input is active — check `active_preset` in `config.yaml` and the
`--preset` you passed.

---

## E. Webcam demo

### "Cannot open camera" / black window
**Fixes, in order:**
1. Try a different camera index: `--source 0`, then `--source 1`.
2. On Linux, check permissions / that no other app holds the camera.
3. **Fallback that always works:** run on a file instead of a camera —
   `python scripts/webcam_infer.py --preset demo --source item.jpg` (still image)
   or `--source clip.mp4` (video). Bring a couple of test images to the venue as
   insurance.

### Low FPS
Use a smaller preset for the live loop (`deploy`/`nano` at 64×64 are much faster
than `demo` at 96×96). FPS is dominated by capture + draw, not INT8 inference
(which is ~2–5 ms).

### Predictions flip rapidly frame to frame
Normal for ambiguous/cluttered frames. Hold a single clear item, fill the frame,
and use even lighting. Confidence will rise and stabilize.

---

## F. STM32 / Edge Impulse (future work — not needed for tomorrow)

These belong to the deployment phase; see `DEPLOYMENT_STM32.md` and
`EDGE_IMPULSE.md`. Quick pointers:
- **Arena too small at runtime on-chip:** raise the tensor-arena size in the
  generated C until allocation succeeds; the export JSON's arena estimate is the
  starting point.
- **X-CUBE-AI import fails:** feed it `model_int8.tflite` (the INT8 artifact),
  not the float model.
- **Edge Impulse BYOM rejects the model:** upload the INT8 `.tflite`; EI expects
  raw-pixel input, which matches this repo's baked preprocessing.
