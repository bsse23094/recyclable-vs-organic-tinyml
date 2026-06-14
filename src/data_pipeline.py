"""
src/data_pipeline.py  --  tf.data loaders + augmentation.

Loads from data/splits/{train,val,test}/<class>/ with a FIXED class order
(recyclable=0, organic=1) so labels never silently flip between machines.
Images are kept in raw 0..255 float range; the model bakes in normalisation.
"""
import os

import src  # noqa: F401
import tensorflow as tf
import tf_keras as keras

AUTOTUNE = tf.data.AUTOTUNE


def _make_augmenter(cfg):
    a = cfg.augment
    layers = []
    if a.get("flip", True):
        layers.append(keras.layers.RandomFlip("horizontal"))
    if a.get("rotation", 0):
        layers.append(keras.layers.RandomRotation(a["rotation"]))
    if a.get("zoom", 0):
        layers.append(keras.layers.RandomZoom(a["zoom"]))
    if a.get("translation", 0):
        layers.append(keras.layers.RandomTranslation(a["translation"], a["translation"]))
    if a.get("contrast", 0):
        layers.append(keras.layers.RandomContrast(a["contrast"]))
    if a.get("brightness", 0):
        layers.append(keras.layers.RandomBrightness(a["brightness"], value_range=(0, 255)))
    return keras.Sequential(layers, name="augment")


def _load_split(cfg, split: str, shuffle: bool):
    directory = os.path.join(cfg.abspath(cfg.splits_dir), split)
    ds = keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=cfg.classes,          # enforce recyclable=0, organic=1
        color_mode="rgb",
        batch_size=cfg.batch_size,
        image_size=(cfg.input_size, cfg.input_size),
        shuffle=shuffle,
        seed=cfg.seed,
    )
    return ds


def make_datasets(cfg, augment_train: bool = True):
    """Returns (train_ds, val_ds, test_ds), all batched & prefetched."""
    train = _load_split(cfg, "train", shuffle=True)
    val = _load_split(cfg, "val", shuffle=False)
    test = _load_split(cfg, "test", shuffle=False)

    if augment_train:
        augmenter = _make_augmenter(cfg)
        train = train.map(lambda x, y: (augmenter(x, training=True), y),
                          num_parallel_calls=AUTOTUNE)

    train = train.prefetch(AUTOTUNE)
    val = val.prefetch(AUTOTUNE)
    test = test.prefetch(AUTOTUNE)
    return train, val, test


def representative_dataset_gen(cfg, n_samples: int = 200):
    """
    Yields raw 0..255 float32 images for INT8 calibration.
    Drawn from the TRAIN split (no augmentation).
    """
    train = _load_split(cfg, "train", shuffle=True).unbatch()
    count = 0
    for image, _ in train:
        yield [tf.expand_dims(tf.cast(image, tf.float32), 0).numpy()]
        count += 1
        if count >= n_samples:
            break
