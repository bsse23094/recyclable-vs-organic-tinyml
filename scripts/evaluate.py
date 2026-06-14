#!/usr/bin/env python3
"""
scripts/evaluate.py  --  Evaluate the trained model on the held-out TEST split.

Reports accuracy, per-class precision / recall / F1, a confusion matrix
(saved as PNG), and a full classification report (saved as TXT). Can evaluate
either the Keras checkpoint (default) or a quantised .tflite model (--tflite).

Usage:
  python scripts/evaluate.py                       # best Keras checkpoint
  python scripts/evaluate.py --preset deploy
  python scripts/evaluate.py --tflite models/demo_..._int8.tflite
"""
import argparse
import os
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src  # noqa: F401
import numpy as np
from src.config import load_config
from src.data_pipeline import make_datasets
from src.utils import get_logger

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
import tf_keras as keras
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)


def collect_truth(test_ds):
    y_true, images = [], []
    for x, y in test_ds:
        images.append(x.numpy())
        y_true.append(y.numpy())
    return np.concatenate(images), np.concatenate(y_true)


def predict_keras(model_path, images):
    model = keras.models.load_model(model_path)
    probs = model.predict(images, verbose=0)
    return np.argmax(probs, axis=1)


def predict_tflite(tflite_path, images):
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    scale, zp = inp["quantization"]
    preds = []
    for img in images:
        x = img[None, ...]
        if inp["dtype"] in (np.int8, np.uint8):
            x = np.round(x / scale + zp).astype(inp["dtype"])
        else:
            x = x.astype(np.float32)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        o = interp.get_tensor(out["index"])[0]
        preds.append(int(np.argmax(o)))
    return np.array(preds)


def plot_cm(cm, classes, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion Matrix")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None)
    ap.add_argument("--tflite", default=None, help="evaluate a .tflite instead of Keras")
    args = ap.parse_args()

    cfg = load_config(args.preset)
    log = get_logger("evaluate", cfg.abspath(cfg.logs_dir))
    models_dir = cfg.abspath(cfg.models_dir)
    logs_dir = cfg.abspath(cfg.logs_dir)

    _, _, test_ds = make_datasets(cfg, augment_train=False)
    images, y_true = collect_truth(test_ds)
    log.info("Test set: %d images", len(y_true))

    if args.tflite:
        tag = "int8_tflite"
        log.info("Evaluating TFLite model: %s", args.tflite)
        y_pred = predict_tflite(args.tflite, images)
    else:
        tag = "keras"
        best = os.path.join(models_dir, f"{cfg.model_stub}_best.keras")
        if not os.path.exists(best):
            log.error("No checkpoint at %s. Train first.", best); sys.exit(1)
        log.info("Evaluating Keras model: %s", best)
        y_pred = predict_keras(best, images)

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    log.info("Accuracy        : %.4f", acc)
    log.info("Precision(macro): %.4f", p)
    log.info("Recall   (macro): %.4f", r)
    log.info("F1-score (macro): %.4f", f1)

    report = classification_report(y_true, y_pred, target_names=cfg.classes,
                                   digits=4, zero_division=0)
    print("\n" + report)
    rpt_path = os.path.join(logs_dir, f"{cfg.model_stub}_{tag}_report.txt")
    with open(rpt_path, "w") as fh:
        fh.write(f"Accuracy: {acc:.4f}\nPrecision(macro): {p:.4f}\n"
                 f"Recall(macro): {r:.4f}\nF1(macro): {f1:.4f}\n\n{report}\n")

    cm = confusion_matrix(y_true, y_pred)
    cm_png = os.path.join(logs_dir, f"{cfg.model_stub}_{tag}_confusion.png")
    plot_cm(cm, cfg.classes, cm_png)
    log.info("Report  -> %s", rpt_path)
    log.info("Confmat -> %s", cm_png)


if __name__ == "__main__":
    main()
