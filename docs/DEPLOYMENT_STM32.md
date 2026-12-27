# STM32U585 Deployment Roadmap

This is the bridge from the laptop INT8 `.tflite` to a running classifier on the
STM32U585. Two supported paths: **A) STM32Cube.AI / TFLite-Micro** (native ST
toolchain) and **B) Edge Impulse** (see `EDGE_IMPULSE.md`). Both are intended to consume the same INT8 model; successful import, operator support and on-board parity must be verified for the chosen toolchain.

## Target board

- **STM32U585AII6Q** — Cortex-M33 @ 160 MHz, **2 MB flash, 786 KB SRAM**,
  Arm TrustZone, low-power. Reference board: **B-U585I-IOT02A** Discovery Kit.
- Camera: an external module on DCMI/SPI (e.g. OV5640 / HM01B0). For a first
  bring-up, a fixed test image flashed into memory removes the camera variable.

## Design choices for the intended MCU deployment

| design choice (already in this repo)        | why it matters on the MCU                        |
|---------------------------------------------|--------------------------------------------------|
| INT8 weights + activations + I/O            | only format the M33 runs efficiently; 4× smaller |
| Preprocessing baked into the graph          | resize RGB, then quantize using input metadata  |
| Builtin TFLite ops only (no Lambda/custom)  | verify support in the selected target toolchain |
| GAP + single Dense head                     | tiny tensor arena, low peak RAM                  |
| 96x96 (demo), 64x64 (deploy/nano) input    | smaller frame buffer and model input            |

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
7. **Wire the camera/test input**: resize to the exported model's HxW,
   arrange RGB channels, and read the input tensor dtype, scale and zero point.
   The exporter requests signed INT8 I/O. For a raw RGB pixel value p,
   compute q = clamp(round(p / scale + zero_point), -128, 127) before
   storing it as int8. Use the actual tensor metadata, not an assumed offset.
   Rescaling is inside the graph; do not normalize pixels a second time.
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
  CAM[Camera / test image] --> BUF[Quantized INT8 input buffer]
  BUF --> RUN[ai_network_run]
  F --> RUN
  RUN --> ARG[argmax -> class]
  ARG --> ACT[LED / UART / LCD]
```

## Memory budget checklist (do this live in Cube.AI)

- [ ] Flash < 2 MB: recorded desktop model files are demo 605.1 KB / deploy 352.7 KB; validate generated code, weights and full firmware size.
- [ ] SRAM < 786 KB: desktop arena estimates are demo 258 KB / deploy 138 KB, not board-measured allocations. Measure target peak RAM.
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

The intended model file and class order (recyclable=0, organic=1) stay the same. Match the exported input quantization and graph preprocessing, and compare identical images on desktop and target before claiming parity. This repository records desktop validation, not a verified STM32 deployment.
