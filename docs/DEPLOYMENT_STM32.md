# STM32U585 Deployment Roadmap

This is the bridge from the laptop INT8 `.tflite` to a running classifier on the
STM32U585. Two supported paths: **A) STM32Cube.AI / TFLite-Micro** (native ST
toolchain) and **B) Edge Impulse** (see `EDGE_IMPULSE.md`). They are
interchangeable because both consume the *same* INT8 model.

## Target board

- **STM32U585AII6Q** — Cortex-M33 @ 160 MHz, **2 MB flash, 786 KB SRAM**,
  Arm TrustZone, low-power. Reference board: **B-U585I-IOT02A** Discovery Kit.
- Camera: an external module on DCMI/SPI (e.g. OV5640 / HM01B0). For a first
  bring-up, a fixed test image flashed into memory removes the camera variable.

## Why the laptop model drops in cleanly

| design choice (already in this repo)        | why it matters on the MCU                        |
|---------------------------------------------|--------------------------------------------------|
| INT8 weights + activations + I/O            | only format the M33 runs efficiently; 4× smaller |
| Preprocessing baked into the graph          | feed raw camera bytes; no float math on device   |
| Builtin TFLite ops only (no Lambda/custom)  | fully supported by Cube.AI / TFLite-Micro        |
| GAP + single Dense head                     | tiny tensor arena, low peak RAM                  |
| 64×96 px input                              | small frame buffer; fast DCMI capture            |

## Path A — STM32Cube.AI / TFLite-Micro (step by step)

1. **Install tooling**: STM32CubeIDE + the **X-CUBE-AI** expansion pack
   (Cube.AI ≥ 9.x supports TFLite INT8 import).
2. **New project** for `STM32U585AII6Q` (or open the B-U585I-IOT02A BSP project).
3. **Enable X-CUBE-AI** in the `.ioc` (Software Packs → STMicroelectronics
   X-CUBE-AI → Application: *Validation* or *Application template*).
4. **Import the network**: add `models/<stub>_int8.tflite`. Cube.AI parses it and
   reports **flash (weights)** and **RAM (activations/arena)**. Cross-check
   against `models/<stub>_export.json` from `export_tflite.py`.
5. **Analyze** in Cube.AI to confirm the arena fits SRAM. If tight, switch the
   active preset to `deploy` or `nano` and re-export.
6. **Generate code** — Cube.AI emits `network.c/.h`, weights, and an inference
   API (`ai_network_run`).
7. **Wire the camera/test input** into the input buffer (uint8, HxWx3, RGB). The
   baked-in `Rescaling` means **no host preprocessing** — feed raw pixels.
8. **Call inference** each frame, read the 2-element output, `argmax` →
   `{recyclable, organic}`. Drive an LED / UART print / LCD with the result.
9. **Flash & run** on the U585. Validate against the laptop predictions on the
   same images (they should match within quantization noise).

```mermaid
flowchart LR
  T[model_int8.tflite] --> X[X-CUBE-AI import]
  X --> G[Generate network.c/.h + weights]
  G --> C[CubeIDE build]
  C --> F[Flash STM32U585]
  CAM[Camera / test image] --> BUF[uint8 input buffer]
  BUF --> RUN[ai_network_run]
  F --> RUN
  RUN --> ARG[argmax -> class]
  ARG --> ACT[LED / UART / LCD]
```

## Memory budget checklist (do this live in Cube.AI)

- [ ] Weights (flash) < 2 MB  — `demo` 605.1 KB / `deploy` 352.7 KB (measured) → comfortable.
- [ ] Activations (arena, RAM) < 786 KB  — `demo` 258 KB / `deploy` 138 KB (measured) → comfortable.
- [ ] Frame buffer + app stack/heap also fit in remaining SRAM.
- [ ] Inference latency acceptable (target: a few hundred ms/frame at 160 MHz;
      smaller preset / smaller input → faster).

## Bring-up order (lowest-risk first)

1. Flash a **single fixed test image** in memory → verify on-device argmax
   matches the laptop. (Removes the camera as a variable.)
2. Add **UART logging** of class + confidence.
3. Integrate the **camera** (DCMI capture → resize to model input).
4. Add the **output actuator** (LED/relay/LCD).
5. Optimise (DMA capture, double buffering, power modes).

## What is intentionally *not* changed between laptop and MCU

The model file, the class order (`recyclable=0, organic=1`), and the
preprocessing. Only the *I/O plumbing* (camera in, GPIO/UART out) is new — which
is exactly the property that makes "prototype on laptop, deploy on STM32" honest.
