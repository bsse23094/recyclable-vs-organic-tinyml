# Architecture

All diagrams below are Mermaid and render directly on GitHub.

## 1. End-to-end pipeline (laptop development → embedded target)

```mermaid
flowchart LR
    A[Kaggle dataset<br/>O / R folders] --> B[01 download<br/>data/raw]
    B --> C[02 prepare + remap<br/>R→recyclable 0<br/>O→organic 1<br/>data/processed]
    C --> D[03 split 70/15/15<br/>data/splits]
    D --> E[train.py<br/>MobileNetV2]
    E --> F[best .keras<br/>checkpoint]
    F --> G[evaluate.py<br/>acc / P / R / F1 / CM]
    F --> H[export_tflite.py<br/>INT8 quantization]
    H --> I[(model_int8.tflite)]
    I --> J[webcam_infer.py<br/>laptop live demo]
    I --> K[STM32U585<br/>future deployment]
    style I fill:#0b7,stroke:#063,color:#fff
    style K fill:#06c,stroke:#024,color:#fff
```

The green `.tflite` node is the single artifact shared by the laptop demo and
the microcontroller — that is what makes this "embedded-first" rather than a
desktop app that is later rewritten.

## 2. Model graph (what gets quantized)

```mermaid
flowchart TD
    IN[Input<br/>HxWx3 uint8 0..255] --> RS[Rescaling<br/>x/127.5 - 1<br/>BAKED IN]
    RS --> MB[MobileNetV2 backbone<br/>alpha 0.35 / 0.20 / 0.10<br/>inverted residual blocks]
    MB --> GP[GlobalAveragePooling2D]
    GP --> DO[Dropout 0.2]
    DO --> FC[Dense 2 + softmax]
    FC --> OUT[probs: recyclable, organic]
    style RS fill:#fc6,stroke:#a70
    style MB fill:#bdf,stroke:#258
```

Preprocessing lives *inside* the graph, so the MCU feeds raw camera pixels and
the same normalisation runs there as in training. The head is intentionally
tiny (GAP + one Dense) to keep the INT8 model small and quantization-friendly.

## 3. Two-phase training (transfer presets)

```mermaid
flowchart LR
    subgraph P1[Phase 1 - head]
      F1[Freeze backbone] --> T1[Train Dense head<br/>lr 1e-3]
    end
    subgraph P2[Phase 2 - fine-tune]
      U2[Unfreeze top layers<br/>from layer 100] --> T2[Train at lr 5e-5]
    end
    P1 --> P2 --> BEST[Best val-accuracy<br/>checkpoint]
```

Scratch presets (`deploy`, `nano`) skip the freeze/unfreeze logic and train the
whole network in a single phase, because there are no pretrained weights to
preserve.

## 4. INT8 inference path on the laptop (mirrors the MCU)

```mermaid
sequenceDiagram
    participant CAM as Webcam frame (BGR)
    participant PRE as Resize + RGB
    participant Q as Quantize to int8<br/>(scale, zero_point)
    participant TFL as TFLite-Micro interpreter
    participant DQ as Dequantize output
    participant UI as Overlay: label, conf, FPS
    CAM->>PRE: HxWx3
    PRE->>Q: raw 0..255
    Q->>TFL: int8 tensor
    TFL->>DQ: int8 logits
    DQ->>UI: probabilities
```

On the STM32U585 the same sequence runs, with the camera (e.g. OV5640) replacing
the webcam and STM32Cube.AI / TFLite-Micro replacing the laptop interpreter.

## 5. Target hardware budget

| resource | STM32U585 | `demo` model | `deploy` model |
|----------|-----------|--------------|----------------|
| Flash    | 2048 KB   | 605.1 KB ✓   | 352.7 KB ✓     |
| SRAM     | 786 KB    | 258 KB ✓     | 138 KB ✓       |
| Core     | Cortex-M33 @ 160 MHz | runs INT8 | runs INT8 |

All figures above are measured from `models/*_export.json`. Both presets fit.
`deploy` honours the original conservative <500 KB / <512 KB targets; `demo`
trades a little extra flash for higher accuracy (92.6% INT8 test accuracy) and
still fits the actual silicon comfortably.
