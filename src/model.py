"""
src/model.py  --  MobileNetV2 model factory.

Design choices that matter for STM32U585 / TFLite-Micro:
  * Preprocessing (Rescaling to [-1, 1]) is BAKED INTO the model graph, so the
    exported .tflite consumes raw 0..255 pixels. On the MCU you just feed the
    camera buffer directly -- no host-side float math, no preprocessing drift
    between training and the embedded runtime.
  * No Lambda layers / custom ops -> stays inside the TFLite-Micro builtin op set.
  * GlobalAveragePooling + single Dense head -> tiny, quantization-friendly.
"""
import src  # noqa: F401  -> forces TF_USE_LEGACY_KERAS before TF import
import tf_keras as keras


def build_model(cfg, training_phase: str = "head"):
    """
    Build a 2-class MobileNetV2 classifier.

    training_phase:
        "head"     -> base frozen (transfer learning phase 1)
        "finetune" -> top base layers unfrozen (transfer learning phase 2)
        ignored when cfg.weights is None (scratch training: everything trains)
    """
    base = keras.applications.MobileNetV2(
        input_shape=cfg.input_shape,
        alpha=cfg.alpha,
        include_top=False,
        weights=cfg.weights,            # "imagenet" or None
    )

    if cfg.weights is None:
        base.trainable = True
    elif training_phase == "finetune" and cfg.fine_tune:
        base.trainable = True
        for layer in base.layers[: cfg.fine_tune_at]:
            layer.trainable = False
    else:  # head phase
        base.trainable = False

    inputs = keras.Input(shape=cfg.input_shape, name="image_uint8_0_255")
    # Bake MobileNetV2 preprocessing (x/127.5 - 1) into the graph.
    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(inputs)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = keras.layers.Dense(
        cfg.num_classes, activation="softmax", name="probs"
    )(x)

    model = keras.Model(inputs, outputs, name=f"mnv2_{cfg.model_stub}")
    return model, base


def compile_model(model, lr: float):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
