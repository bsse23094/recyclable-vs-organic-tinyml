# Edge Impulse Integration Roadmap

Edge Impulse (EI) is an alternative deployment path to STM32Cube.AI. It can
either **host the whole pipeline** or **ingest the model trained here**. Both
end at a C++ library you flash to the STM32U585.

## Option 1 — Bring this dataset/model into Edge Impulse

1. Create a project at studio.edgeimpulse.com → **Image** project,
   classification, two labels: `recyclable`, `organic`.
2. **Upload data** with the EI uploader, preserving the split:
   ```bash
   # one class/split at a time; EI infers the label from --label
   edge-impulse-uploader --category training --label recyclable data/splits/train/recyclable/*
   edge-impulse-uploader --category training --label organic    data/splits/train/organic/*
   edge-impulse-uploader --category testing  --label recyclable data/splits/test/recyclable/*
   edge-impulse-uploader --category testing  --label organic    data/splits/test/organic/*
   ```
3. **Impulse design**: Image block (96×96 or 64×64, RGB) →
   **Transfer Learning (Images)** block → choose **MobileNetV2 alpha 0.35**
   (matches the `demo` preset) or a 0.1/0.2 variant for the tightest build.
4. **Training settings**: enable **"Quantize (int8)"** and (optionally)
   the EON Compiler / EON Tuner for the smallest RAM/flash footprint.
5. **Model testing** tab → run on the held-out test set; compare F1 to the
   numbers from this repo's `evaluate.py`.
6. **Deployment** tab → target **STM32 / B-U585I-IOT02A** or
   "C++ library" → download. Integrate `run_classifier()` in CubeIDE.

```mermaid
flowchart LR
  D[data/splits] --> U[edge-impulse-uploader]
  U --> IM[Impulse: Image + Transfer Learning]
  IM --> QT[Train + INT8 quantize + EON]
  QT --> TST[Model testing]
  QT --> DEP[Deploy: STM32 / C++ library]
  DEP --> MCU[Flash STM32U585]
```

## Option 2 — Upload the already-trained `.tflite`

EI's **"Bring Your Own Model" (BYOM)** accepts a TFLite file:

1. Train + export here (`scripts/export_tflite.py`).
2. EI Studio → **Upload your model** → select `models/<stub>_int8.tflite`,
   set input shape (HxWx3, uint8, 0–255 — our baked-in preprocessing means no
   extra scaling on the EI side) and the two output labels.
3. Validate, then **Deploy → STM32 / C++ library**.

## Why this repo is already EI-compatible

- **Legacy Keras 2 + builtin ops** → the exported graph imports without custom
  op errors.
- **INT8 I/O + baked preprocessing** → the EI input block is a plain image
  block; no preprocessing mismatch.
- **Two labels, fixed order** → maps 1:1 to EI's two output classes.

## Picking a path for the viva

- **STM32Cube.AI** = closer to bare metal, more control, the "ST-native" answer.
- **Edge Impulse** = faster bring-up, EON Tuner auto-optimises RAM/flash, great
  for iterating on alpha/input-size trade-offs without re-coding.

Either way the model architecture, INT8 quantization, and class semantics are
identical to the laptop prototype.
