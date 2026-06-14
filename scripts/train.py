#!/usr/bin/env python3
"""
scripts/train.py  --  Train the MobileNetV2 classifier.

Transfer presets (demo): phase 1 trains the head with the base frozen, then
phase 2 fine-tunes the top base layers at a low LR. Scratch presets (deploy/
nano) train the whole network in one phase.

Artifacts written to models/ and logs/:
  models/<stub>_best.keras      best-val-accuracy checkpoint
  models/<stub>_final.keras     last-epoch model
  logs/<stub>_history.csv       per-epoch metrics
  logs/<stub>_training.png      accuracy & loss curves

Usage:
  python scripts/train.py                # uses active_preset in config.yaml
  python scripts/train.py --preset deploy
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src  # noqa: F401  (sets TF_USE_LEGACY_KERAS)
from src.config import load_config
from src.data_pipeline import make_datasets
from src.model import build_model, compile_model
from src.utils import get_logger, set_global_seed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tf_keras as keras


def plot_history(histories, out_png):
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history.get("accuracy", [])
        val_acc += h.history.get("val_accuracy", [])
        loss += h.history.get("loss", [])
        val_loss += h.history.get("val_loss", [])
    epochs = range(1, len(acc) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, acc, label="train")
    ax1.plot(epochs, val_acc, label="val")
    ax1.set_title("Accuracy"); ax1.set_xlabel("epoch"); ax1.legend(); ax1.grid(alpha=.3)
    ax2.plot(epochs, loss, label="train")
    ax2.plot(epochs, val_loss, label="val")
    ax2.set_title("Loss"); ax2.set_xlabel("epoch"); ax2.legend(); ax2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_png, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None, help="demo | deploy | nano")
    args = ap.parse_args()

    cfg = load_config(args.preset)
    log = get_logger("train", cfg.abspath(cfg.logs_dir))
    set_global_seed(cfg.seed)

    models_dir = cfg.abspath(cfg.models_dir)
    logs_dir = cfg.abspath(cfg.logs_dir)
    os.makedirs(models_dir, exist_ok=True)

    log.info("Preset=%s  MobileNetV2 alpha=%s  input=%s  weights=%s",
             cfg.preset_name, cfg.alpha, cfg.input_shape, cfg.weights or "scratch")

    train_ds, val_ds, _ = make_datasets(cfg, augment_train=True)

    best_path = os.path.join(models_dir, f"{cfg.model_stub}_best.keras")
    final_path = os.path.join(models_dir, f"{cfg.model_stub}_final.keras")
    csv_path = os.path.join(logs_dir, f"{cfg.model_stub}_history.csv")

    common_cbs = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy",
                                        save_best_only=True, mode="max", verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                      patience=cfg.early_stopping_patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=cfg.reduce_lr_patience, verbose=1),
        keras.callbacks.CSVLogger(csv_path, append=False),
    ]

    histories = []

    # ---- Phase 1: head (base frozen for transfer; full net for scratch) ----
    model, base = build_model(cfg, training_phase="head")
    compile_model(model, cfg.lr_head)
    n_params = model.count_params()
    log.info("Trainable params (phase 1): %s of %s",
             f"{sum(keras.backend.count_params(w) for w in model.trainable_weights):,}",
             f"{n_params:,}")
    log.info("Phase 1: training head for up to %d epochs ...", cfg.epochs_head)
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=cfg.epochs_head, callbacks=common_cbs, verbose=2)
    histories.append(h1)

    # ---- Phase 2: fine-tune (transfer presets only) ----
    if cfg.weights and cfg.fine_tune:
        log.info("Phase 2: fine-tuning top base layers (from layer %d) ...",
                 cfg.fine_tune_at)
        # rebuild graph trainability, keep learned weights
        base.trainable = True
        for layer in base.layers[: cfg.fine_tune_at]:
            layer.trainable = False
        compile_model(model, cfg.lr_finetune)
        log.info("Trainable params (phase 2): %s",
                 f"{sum(keras.backend.count_params(w) for w in model.trainable_weights):,}")
        h2 = model.fit(train_ds, validation_data=val_ds,
                       epochs=cfg.epochs_finetune, callbacks=common_cbs, verbose=2)
        histories.append(h2)

    model.save(final_path)
    png = os.path.join(logs_dir, f"{cfg.model_stub}_training.png")
    plot_history(histories, png)

    log.info("Saved best  -> %s", best_path)
    log.info("Saved final -> %s", final_path)
    log.info("Curves      -> %s", png)
    log.info("Next: python scripts/evaluate.py --preset %s", cfg.preset_name)


if __name__ == "__main__":
    main()
