#!/usr/bin/env python3
"""
scripts/export_tflite.py  --  Convert the trained Keras model to TFLite.

Produces two files in models/:
  <stub>_float32.tflite   reference float model
  <stub>_int8.tflite      full-integer INT8 model (weights + activations + I/O)

INT8 is the embedded target: 4x smaller than float32, and the only format
TFLite-Micro runs efficiently on the Cortex-M33 in the STM32U585. Input and
output tensors are int8 so the camera buffer can be fed directly.

Also prints a flash/RAM budget report and writes models/<stub>_export.json.

Usage:
  python scripts/export_tflite.py --preset demo
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src  # noqa: F401
import numpy as np
from src.config import load_config
from src.data_pipeline import representative_dataset_gen
from src.utils import get_logger, human_bytes

import tensorflow as tf
import tf_keras as keras

# STM32U585 reference budget (datasheet): 2 MB flash, 786 KB SRAM.
STM32U585_FLASH_KB = 2048
STM32U585_SRAM_KB = 786


def estimate_arena_kb(interpreter):
    """
    Rough TFLite-Micro arena estimate = sum of the two largest intermediate
    tensors (double-buffer worst case) + a 10 KB overhead pad. The real number
    comes from the STM32 X-CUBE-AI / TFLM build; this is a planning figure.
    """
    sizes = []
    for d in interpreter.get_tensor_details():
        shp = d.get("shape")
        if shp is None or len(shp) == 0:
            continue
        n = int(np.prod(shp))
        bytes_per = 1 if d["dtype"] in (np.int8, np.uint8) else 4
        sizes.append(n * bytes_per)
    sizes.sort(reverse=True)
    top2 = sum(sizes[:2]) if len(sizes) >= 2 else sum(sizes)
    return (top2 / 1024.0) + 10.0


def convert(model, cfg, int8: bool):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if int8:
        conv.representative_dataset = lambda: representative_dataset_gen(cfg, 200)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None)
    args = ap.parse_args()

    cfg = load_config(args.preset)
    log = get_logger("export", cfg.abspath(cfg.logs_dir))
    models_dir = cfg.abspath(cfg.models_dir)

    best = os.path.join(models_dir, f"{cfg.model_stub}_best.keras")
    if not os.path.exists(best):
        log.error("No checkpoint at %s. Train first.", best); sys.exit(1)
    model = keras.models.load_model(best)

    f32_path = os.path.join(models_dir, f"{cfg.model_stub}_float32.tflite")
    int8_path = os.path.join(models_dir, f"{cfg.model_stub}_int8.tflite")

    log.info("Converting float32 ...")
    f32 = convert(model, cfg, int8=False)
    open(f32_path, "wb").write(f32)

    log.info("Converting INT8 (calibrating on 200 train images) ...")
    int8 = convert(model, cfg, int8=True)
    open(int8_path, "wb").write(int8)

    interp = tf.lite.Interpreter(model_content=int8)
    interp.allocate_tensors()
    arena_kb = estimate_arena_kb(interp)
    f32_kb = len(f32) / 1024
    int8_kb = len(int8) / 1024

    report = {
        "preset": cfg.preset_name,
        "alpha": cfg.alpha,
        "input_size": cfg.input_size,
        "weights": cfg.weights or "scratch",
        "float32_tflite_KB": round(f32_kb, 1),
        "int8_tflite_KB": round(int8_kb, 1),
        "estimated_arena_KB": round(arena_kb, 1),
        "flash_fits_U585": int8_kb < STM32U585_FLASH_KB,
        "ram_fits_U585": arena_kb < STM32U585_SRAM_KB,
    }
    json.dump(report, open(os.path.join(models_dir, f"{cfg.model_stub}_export.json"), "w"),
              indent=2)

    log.info("=" * 60)
    log.info("EXPORT REPORT  (%s)", cfg.model_stub)
    log.info("  float32 .tflite : %s", human_bytes(len(f32)))
    log.info("  INT8    .tflite : %s   (flash)", human_bytes(len(int8)))
    log.info("  est. RAM arena  : ~%.0f KB", arena_kb)
    log.info("  STM32U585 flash : %d KB  -> %s", STM32U585_FLASH_KB,
             "FITS" if report["flash_fits_U585"] else "TOO BIG")
    log.info("  STM32U585 SRAM  : %d KB  -> %s", STM32U585_SRAM_KB,
             "FITS" if report["ram_fits_U585"] else "TOO BIG")
    log.info("=" * 60)
    log.info("Saved: %s", int8_path)
    log.info("Next: python scripts/webcam_infer.py --preset %s", cfg.preset_name)


if __name__ == "__main__":
    main()
