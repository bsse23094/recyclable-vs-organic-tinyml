#!/usr/bin/env python3
"""
scripts/webcam_infer.py  --  Real-time inference demo (the live demo for tomorrow).

Runs the quantised INT8 .tflite model (same artifact that ships to the STM32U585)
on a webcam, video file, or single image, and overlays:
    * predicted class  (RECYCLABLE / ORGANIC)
    * confidence score
    * live FPS
    * inference latency (ms)

It deliberately runs the INT8 model -- not the float Keras model -- so what you
demo on the laptop is byte-for-byte the model that will run on the MCU.

Usage:
  python scripts/webcam_infer.py --preset demo                 # default webcam (0)
  python scripts/webcam_infer.py --source 1                    # second camera
  python scripts/webcam_infer.py --source path/to/clip.mp4     # video file
  python scripts/webcam_infer.py --source path/to/photo.jpg    # single image
  python scripts/webcam_infer.py --model models/xxx_int8.tflite

Press 'q' to quit (webcam/video) ; any key to close (image).
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src  # noqa: F401
import cv2
import numpy as np
from src.config import load_config
from src.utils import get_logger

import tensorflow as tf

# index 0 -> recyclable, 1 -> organic  (must match training class order)
COLORS = {"recyclable": (0, 200, 0), "organic": (0, 140, 255)}  # BGR


def find_int8_model(cfg):
    explicit = os.path.join(cfg.abspath(cfg.models_dir), f"{cfg.model_stub}_int8.tflite")
    if os.path.exists(explicit):
        return explicit
    cand = sorted(glob.glob(os.path.join(cfg.abspath(cfg.models_dir), "*_int8.tflite")))
    return cand[0] if cand else None


class Classifier:
    def __init__(self, tflite_path, classes, log):
        self.classes = classes
        self.log = log
        self.interp = tf.lite.Interpreter(model_path=tflite_path)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        _, self.h, self.w, _ = self.inp["shape"]
        self.scale, self.zp = self.inp["quantization"]
        self.out_scale, self.out_zp = self.out["quantization"]
        log.info("Loaded %s  input=%dx%d  dtype=%s",
                 os.path.basename(tflite_path), self.w, self.h, self.inp["dtype"].__name__)

    def predict(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.w, self.h)).astype(np.float32)  # raw 0..255
        if self.inp["dtype"] in (np.int8, np.uint8):
            x = np.round(rgb / self.scale + self.zp).astype(self.inp["dtype"])
        else:
            x = rgb.astype(np.float32)
        x = np.expand_dims(x, 0)
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        o = self.interp.get_tensor(self.out["index"])[0].astype(np.float32)
        if self.out["dtype"] in (np.int8, np.uint8):
            o = (o - self.out_zp) * self.out_scale     # dequantise to probabilities
        idx = int(np.argmax(o))
        return self.classes[idx], float(o[idx])


def draw_overlay(frame, label, conf, fps, latency_ms):
    h, w = frame.shape[:2]
    color = COLORS.get(label, (255, 255, 255))
    cv2.rectangle(frame, (0, 0), (w, 64), (32, 32, 32), -1)
    cv2.putText(frame, f"{label.upper()}  {conf*100:5.1f}%", (12, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS | {latency_ms:4.1f} ms", (w - 230, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2, cv2.LINE_AA)
    # confidence bar
    bar_w = int((w - 24) * conf)
    cv2.rectangle(frame, (12, 54), (12 + bar_w, 60), color, -1)
    return frame


def run_stream(source, clf, log):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        log.error("Could not open video source '%s'. "
                  "Try a different --source, or pass an image/video path.", source)
        return
    fps, frames, t0 = 0.0, 0, time.time()
    log.info("Streaming... press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            log.info("End of stream / no frame."); break
        t = time.time()
        try:
            label, conf = clf.predict(frame)
        except Exception as e:
            log.error("Inference error: %s", e); continue
        latency = (time.time() - t) * 1000
        frames += 1
        if time.time() - t0 >= 0.5:
            fps = frames / (time.time() - t0); frames, t0 = 0, time.time()
        frame = draw_overlay(frame, label, conf, fps, latency)
        cv2.imshow("Recyclable vs Organic - INT8 TinyML demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


def run_image(path, clf, log):
    frame = cv2.imread(path)
    if frame is None:
        log.error("Could not read image: %s", path); return
    t = time.time()
    label, conf = clf.predict(frame)
    latency = (time.time() - t) * 1000
    log.info("Prediction: %s (%.1f%%) in %.1f ms", label, conf * 100, latency)
    frame = draw_overlay(frame, label, conf, 0.0, latency)
    cv2.imshow("Prediction (press any key to close)", frame)
    cv2.waitKey(0); cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None)
    ap.add_argument("--source", default="0",
                    help="webcam index (0,1,...), or path to image/video")
    ap.add_argument("--model", default=None, help="path to an int8 .tflite")
    args = ap.parse_args()

    cfg = load_config(args.preset)
    log = get_logger("inference", cfg.abspath(cfg.logs_dir))

    model_path = args.model or find_int8_model(cfg)
    if not model_path or not os.path.exists(model_path):
        log.error("No INT8 model found. Run scripts/export_tflite.py first."); sys.exit(1)
    clf = Classifier(model_path, cfg.classes, log)

    # Decide source type.
    src = args.source
    if src.isdigit():
        run_stream(int(src), clf, log)
    elif src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        run_image(src, clf, log)
    else:
        run_stream(src, clf, log)   # treat as video file / stream URL


if __name__ == "__main__":
    main()
