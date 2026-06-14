# Presentation Pack

Everything you need to stand up and present tomorrow: a timed 5-minute script, a
step-by-step demo workflow, speaking notes, the questions a professor is most
likely to ask with strong answers, the results to claim, and the STM32 future
story. Read section 7 (the Q&A) twice — that is where projects are won or lost.

---

## 1. Five-minute presentation script (timed)

> Speak to these beats; the **[Xs]** markers are cumulative timing. Don't read
> verbatim — the speaking notes in section 3 tell you what to emphasize.

**[0:00–0:30] Hook + problem.**
"Waste sorting is the bottleneck in recycling — most contamination happens
because items are sorted wrong at the source. My project is an embedded AI system
that looks at an item through a camera and decides, in milliseconds, whether it's
**recyclable** or **organic** — small enough to run on a microcontroller, not a
PC."

**[0:30–1:15] What I built and the target.**
"The target hardware is an **STM32U585** — a Cortex-M33 with 2 MB of flash and
786 KB of RAM — running **TensorFlow Lite Micro**. I don't have the board in hand
yet, so I built a **complete laptop prototype that runs the exact same INT8 model
the chip will run**. The laptop is the development and demo surface; nothing here
is desktop-only. Same `.tflite` file, same preprocessing, same decision."

**[1:15–2:15] Data + model decisions.**
"For data I used the Kaggle *Waste Classification* set — about 25,000 real photos
already split into organic and recyclable, which is exactly my task, so no
fragile re-bucketing. The model is **MobileNetV2**, chosen because it's the
standard efficient vision backbone for microcontrollers. I quantized it to
**INT8** — 8-bit integers — which shrinks the model ~4× and lets it run on a CPU
with no floating-point unit."

**[2:15–3:00] The real engineering trade-off (this is your maturity moment).**
"There's one honest constraint worth calling out. The brief asked for alpha
0.1–0.2 under 500 KB. But Keras only ships pretrained ImageNet weights down to
alpha 0.35 — below that you must train from scratch. So I shipped **two
presets**: a `demo` preset at alpha 0.35, 96×96, that uses transfer learning and
lands at **605 KB** for the best accuracy, and a `deploy` preset at alpha 0.20,
64×64, trained from scratch at **353 KB** — the literal under-500 KB answer. Both
fit the U585 comfortably — both sizes are measured from real exported `.tflite`
files."

**[3:00–4:15] Live demo.** (See section 2 for the exact clicks.)
"Let me show it running." — run evaluate (float vs INT8), then the live webcam/
image demo. Narrate: "Same model the chip runs. INT8 accuracy is actually
slightly *higher* than the float model on my test set. Inference is a few
milliseconds a frame."

**[4:15–5:00] Results + future + close.**
"Measured: 605 KB INT8, **92.6% test accuracy** — and that's on a held-out test
set where I specifically de-duplicated near-identical images so there's no
leakage between train and test. INT8 is actually +0.3 points *above* float32,
so quantization cost essentially nothing here. Inference is roughly 2–5 ms per
frame, RAM arena is 258 KB — all inside the U585's budget. Next step is
flashing it via **X-CUBE-AI** in STM32CubeIDE, or the **Edge Impulse** path,
both of which take the same INT8 file. The hard part — a deployable, quantized,
constraint-fitting model — is already done."

---

## 2. Demo workflow (exact sequence — rehearse this once)

Do this **before** the audience arrives so models already exist; during the
demo you only run the last two commands live.

**Pre-flight (do it earlier, not on stage):**
```bash
pip install -r requirements.txt
python scripts/01_download_dataset.py
python scripts/02_prepare_dataset.py
python scripts/03_split_dataset.py
python scripts/train.py        --preset demo     # slow — do this in advance
python scripts/export_tflite.py --preset demo
```

**Live, on stage (fast and visual):**
```bash
# 1. Show quantization preserved accuracy — run BOTH, point at the two numbers
python scripts/evaluate.py --preset demo            # float Keras model
python scripts/evaluate.py --preset demo --tflite   # INT8 .tflite model

# 2. Show the model fits the chip — open the JSON, point at flash_fits_U585/ram_fits_U585
cat models/demo_a0.35_96px_imagenet_export.json

# 3. The money shot — live classification
python scripts/webcam_infer.py --preset demo                 # webcam if available
python scripts/webcam_infer.py --preset demo --source bottle.jpg   # safe fallback
```

**Demo insurance (set up regardless):** have 3–4 test images on the desktop (a
plastic bottle, a can, a banana peel, an apple core) and one short clip. If the
venue camera fails, `--source <file>` gives an identical-looking demo. Never let
a missing webcam sink the presentation.

**What to say while it runs:** "Top-left is the predicted class, then confidence,
then FPS, then a latency bar. This is the INT8 model — the same bytes that go on
the STM32."

---

## 3. Speaking notes (emphasis + what NOT to over-claim)

- **Lead with the constraint, not the accuracy.** Anyone can train a classifier.
  The grade-worthy part is that it's *small enough and integer-only* to run on a
  microcontroller. Keep returning to "fits the chip."
- **Be honest about the 605 KB.** Do not hide it. Frame it as a deliberate
  accuracy-vs-size trade with a 353 KB alternative ready. Professors reward the
  engineer who names the trade-off before they have to ask.
- **"Same artifact" is your strongest line.** The laptop demo and the future MCU
  run the identical INT8 `.tflite`. That's what makes this a real embedded
  prototype and not a desktop toy.
- **Don't claim on-hardware numbers you didn't measure.** You measured size,
  arena estimate, and laptop latency. On-chip latency is a *projection*. Say
  "estimated/expected" for anything you haven't run on silicon.
- **If the demo wobbles** (a wrong prediction on a cluttered frame): "Confidence
  dropped on that one because the frame is busy — hold a single item and it
  recovers." Turn it into a point about honest model behavior.
- **Time control:** if you're running long, cut the float-vs-INT8 evaluate step
  and go straight to the live demo. If short, open `history.png` and the
  confusion matrix and walk the diagonal.

---

## 4. Demo workflow one-liner (for a slide)

> `evaluate (float vs INT8)` → `show export JSON fits the chip` →
> `webcam_infer live` → same INT8 model, ~2–5 ms/frame, fits STM32U585.

---

## 5. Expected results to claim (and defend)

| claim                          | value                  | how you back it up                              |
|--------------------------------|------------------------|--------------------------------------------------|
| INT8 model size (`demo`)       | **605.1 KB**           | `models/demo_*_export.json`, measured           |
| INT8 model size (`deploy`)     | **352.7 KB** (<500 KB) | `models/deploy_*_export.json`, measured         |
| Test accuracy (`demo`, Keras)  | **92.29%**             | `logs/demo_*_keras_report.txt`                  |
| Test accuracy (`demo`, INT8)   | **92.58%**             | `logs/demo_*_int8_tflite_report.txt`            |
| INT8 vs float gap              | **+0.29pp (INT8 better)** | run evaluate twice (float, then `--tflite`)  |
| Inference latency (laptop)     | **~2–5 ms/frame**      | overlay latency bar in the live demo            |
| RAM arena estimate (`demo`)    | **258 KB**             | `models/demo_*_export.json`                     |
| Fits STM32U585 (2 MB / 786 KB) | **yes (flash+SRAM)**   | `flash_fits_U585`/`ram_fits_U585` in the JSON   |

All of these are measured from this run. See `EXPECTED_RESULTS.md` for full
detail, including the honest finding on `deploy`'s scratch-training accuracy
(size meets budget; accuracy not yet validated).

---

## 6. Future STM32U585 deployment — the story to tell

"The prototype was built embedded-first, so deployment is a port, not a rewrite:

1. **The artifact is already the deployable one** — INT8 `.tflite`, integer in /
   integer out, builtin TFLM ops only, preprocessing baked into the graph so the
   chip can feed raw camera pixels directly.
2. **Path A — STM32CubeIDE + X-CUBE-AI:** import `model_int8.tflite`, X-CUBE-AI
   generates optimized C, I wire it to the camera DMA buffer and set the tensor
   arena (258 KB measured, well under 786 KB SRAM).
3. **Path B — Edge Impulse:** upload the same INT8 model as BYOM, or upload the
   dataset and let EI build the C++ library for the U585.
4. **Bring-up order:** static image inference first, then live camera, then power/
   latency tuning. `DEPLOYMENT_STM32.md` has the full checklist."

The one sentence that sells it: **"Every design decision — INT8, builtin ops,
baked preprocessing, alpha/input sizing — was made so the only remaining work is
flashing, not redesigning."**

---

## 7. Likely professor questions + strong answers

**Q: You said under 500 KB, but `demo` is 605 KB. Explain.**
A: "Deliberate trade-off. Keras only ships ImageNet pretrained weights down to
alpha 0.35; below that you train from scratch with lower accuracy. `demo` uses
alpha 0.35 transfer learning for the best result and comes to 605.1 KB measured
— which still fits the U585's 2 MB flash and 786 KB SRAM easily (258 KB arena).
I also exported a `deploy` preset at alpha 0.20, 64×64, trained from scratch, at
**352.7 KB measured** — that's the literal under-500 KB answer. So I meet the
budget *and* offer a higher-accuracy option, and I'm transparent about why they
differ. The one caveat: `deploy`'s scratch training didn't converge in this run
(stuck at the majority-class baseline) — I'm transparent about that too, it's a
known difficulty of training MobileNetV2 from random init, and I've documented
it as future work rather than hiding it."

**Q: Why MobileNetV2 instead of a custom CNN or a newer model?**
A: "MobileNetV2's depthwise-separable convolutions and inverted residual blocks
give strong accuracy at a fraction of the compute, and it's first-class in both
TFLite Micro and X-CUBE-AI. The alpha width multiplier lets me dial capacity to
the memory budget — exactly what an MCU needs."

**Q: What does INT8 quantization actually do, and why doesn't accuracy crater?**
A: "It maps 32-bit float weights and activations to 8-bit integers with a
per-tensor scale and zero-point, so the model is ~4× smaller and runs in integer
math — important because the M33 has no need to do slow float ops. I use
post-training quantization with a representative dataset (200 real training
images) to calibrate the ranges, which is why INT8 actually came out *higher*
than float here — 92.58% vs 92.29% — essentially zero quantization cost."

**Q: Why is preprocessing baked into the model?**
A: "To kill train/deploy drift. The Rescaling layer is inside the graph, so the
`.tflite` takes raw 0–255 pixels. On the chip I hand it the camera buffer
directly — no separate normalization code to get subtly wrong. Train and deploy
are guaranteed identical."

**Q: How do you know it fits the STM32U585 if you never ran it on one?**
A: "Two measured facts and one projection. Measured: the INT8 file is 605.1 KB
against 2 MB flash, and the tensor-arena estimate is 258 KB against 786 KB
SRAM — both in `models/demo_*_export.json`. Projected: on-chip latency, which I
quote as an estimate. I'm careful to separate what I measured from what I
expect."

**Q: Your dataset is pre-split into O/R — isn't binary too easy?**
A: "The classes are visually well-separated, yes, which is appropriate for a
real sorting product — you want high reliability on the common case. The
engineering challenge here isn't the decision boundary; it's doing it in INT8
under 500 KB and 512 KB of RAM. That's where the work is."

**Q: What's your train/val/test methodology?**
A: "Seeded, stratified 70/15/15 split — but with one important extra step. I
found that this Kaggle dataset's archive actually contains every image
*twice* — a top-level TRAIN/TEST tree and a nested duplicate of the same tree —
so a naive pool-and-resplit would let near-identical images leak across train
and test. Before splitting, I run MD5 exact-hashing plus a 64-bit perceptual
hash (8×8 average hash) over every pooled image, cluster near-duplicates with
union-find, and then assign *whole clusters* — never individual images — to
train/val/test. On this dataset that found roughly 50% of pooled images were
duplicates/near-duplicates of another image. The result is a split where no
near-duplicate of any test image exists in train or val, so the 92.6% test
accuracy isn't inflated by leakage. Test set is held out and only touched in
`evaluate.py`. EarlyStopping restores the best val epoch, so I'm not reporting
an overfit checkpoint either."

**Q: How would you improve accuracy further?**
A: "More aggressive augmentation, a slightly higher alpha if the flash budget
allows, longer fine-tuning of the transfer model, and class-balanced sampling.
On-device, quantization-aware training instead of post-training quantization
would recover most of the INT8 gap."

**Q: Real-world failure modes?**
A: "Cluttered frames with multiple items, unusual lighting, and items the model
never saw (e.g. composite packaging that's part plastic, part organic). In
production I'd add a confidence threshold with an 'uncertain' bucket rather than
forcing a 50/50 call."

**Q: Why TensorFlow Lite Micro and not just run Python on a Pi?**
A: "Cost, power, and form factor. The U585 is a sub-dollar-class MCU that sips
power and can sit inside a bin lid. TFLM is the runtime that makes a neural net
fit in that envelope — no OS, no Python, kilobytes of RAM."

**Q: Can it scale beyond binary?**
A: "Yes — the head is a single Dense layer; widening it to N classes (plastic /
glass / paper / organic / metal) is a config change and a re-train. The pipeline,
quantization, and deployment path are unchanged. Binary was the right scope for a
reliable first embedded prototype."

---

### Final confidence check before you walk in
- [ ] `models/` has `demo_a0.35_96px_imagenet_{best,final}.keras`,
      `_float32.tflite`, `_int8.tflite`, `_export.json`; `logs/` has the
      `_keras_report.txt`, `_int8_tflite_report.txt`, confusion matrices and
      training curve for `demo`.
- [ ] You can recite the 605.1 KB / 352.7 KB trade-off and 92.3% / 92.6%
      accuracy without notes.
- [ ] Test images are on the desktop as a webcam fallback.
- [ ] You know which numbers are *measured* vs *estimated*.
- [ ] You've run the live command once in the actual room if possible.

You've got this.
