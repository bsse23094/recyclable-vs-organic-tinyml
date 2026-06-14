"""
recyclable-vs-organic-tinyml source package.

IMPORTANT: We force legacy Keras 2 (tf-keras) for the whole project.
TensorFlow 2.16+ defaults to Keras 3, whose TFLite/SavedModel converter path
is unstable for INT8 quantization and is NOT what Edge Impulse / TFLite-Micro
tooling expects. Setting this env var BEFORE TensorFlow is imported makes
`tensorflow.keras` resolve to Keras 2, which is the stable, embedded-friendly
path. Every entry-point script imports `src` first, so this runs early enough.
"""
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
