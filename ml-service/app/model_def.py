"""
Shared model architecture, used by both `train.py` and `bootstrap_model.py`.

MobileNetV2 transfer-learning classifier. MobileNetV2's `preprocess_input`
(scales [0,255] -> [-1,1]) is baked into the graph, so callers — including the
TFLite runtime — feed plain resized RGB float32 in [0,255] and need no separate
preprocessing step.
"""
from __future__ import annotations

import tempfile

import tensorflow as tf
from tensorflow.keras import Model, layers


def build_model(num_classes: int, img_size: int = 224):
    """Returns (model, base_model). `base_model` is exposed so training can
    unfreeze it for the fine-tune phase."""
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))  # raw RGB, [0,255]
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return Model(inputs, outputs, name="agritech_mobilenetv2"), base


def to_tflite(model: Model, quantize: bool = False) -> bytes:
    """Convert to a float32 TFLite model (default).

    Goes via a SavedModel export rather than `from_keras_model`: under TF 2.16 /
    Keras 3 the direct Keras->TFLite path fails on nested functional models
    (MLIR 'missing attribute value' on ReadVariableOp). Exporting a SavedModel
    freezes variables to constants, which converts cleanly.

    Quantization is OFF by default for portability: `Optimize.DEFAULT`
    (dynamic-range) emits newer builtin op versions (e.g. FULLY_CONNECTED v12)
    that an older serving runtime's interpreter may not register. A plain float32
    model uses widely-supported op versions, so a model trained on a newer TF
    (e.g. Colab) still loads in the local serving runtime. Enable `quantize=True`
    only when the serving runtime's TFLite version matches the converter's."""
    with tempfile.TemporaryDirectory() as saved_dir:
        model.export(saved_dir)  # Keras 3 SavedModel (serving signature)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        return converter.convert()
