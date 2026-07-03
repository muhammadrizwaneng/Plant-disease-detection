"""
Real model inference: loads a TFLite crop-disease classifier and runs an actual
forward pass on the uploaded image. No hashing, no hardcoded class — the
prediction comes from the model's softmax output.

Expected artifacts in MODEL_DIR (default: ml-service/models):
  - model.tflite      the exported classifier (MobileNetV2, preprocessing baked in)
  - labels.json       ["Apple___Apple_scab", ...] in the model's output order
  - model_meta.json   {"img_size": 224, "trained": true/false, ...}

Produce them with `train.py` (real PlantVillage training) or `bootstrap_model.py`
(architecture-correct, untrained — makes the pipeline runnable immediately).
"""
from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))


def _norm_crop(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


CROP_ALIASES: dict[str, set[str]] = {
    "bellpepper": {"pepperbell", "pepper", "bellpepper"},
    "corn": {"cornmaize", "corn", "maize"},
    "maize": {"cornmaize", "corn", "maize"},
    "pepper": {"pepperbell", "pepper", "bellpepper"},
}


class Classifier:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.loaded = False
        self.labels: list[str] = []
        self.img_size = 224
        self.trained = False
        self.meta: dict[str, Any] = {}
        self.input_shape: list[int] = []
        self.output_shape: list[int] = []
        self.output_classes = 0
        self._interpreter: Optional[tf.lite.Interpreter] = None
        self._input_index = None
        self._output_index = None
        self._input_dtype = np.float32
        self._input_quantization: tuple[float, int] = (0.0, 0)
        self.load_error: Optional[str] = None
        self._try_load()

    @staticmethod
    def _read_labels(labels_path: Path) -> list[str]:
        raw = json.loads(labels_path.read_text())
        if isinstance(raw, list):
            labels = raw
        elif isinstance(raw, dict):
            # Accept common Colab/Keras formats:
            # {"0": "Apple___healthy", ...} or {"class_names": [...]}.
            if isinstance(raw.get("class_names"), list):
                labels = raw["class_names"]
            elif isinstance(raw.get("labels"), list):
                labels = raw["labels"]
            else:
                labels = [raw[str(i)] for i in range(len(raw)) if str(i) in raw]
        else:
            raise ValueError("labels.json must be a list or an index-to-label object.")

        if not labels or not all(isinstance(label, str) and label for label in labels):
            raise ValueError("labels.json must contain one non-empty string per model class.")
        return labels

    @staticmethod
    def _label_crop(label: str) -> str:
        crop, _, _condition = label.partition("___")
        return _norm_crop(crop)

    def _crop_indices(self, crop_hint: str | None) -> list[int]:
        if not crop_hint:
            return list(range(len(self.labels)))

        wanted = _norm_crop(crop_hint)
        aliases = CROP_ALIASES.get(wanted, {wanted})
        return [
            idx
            for idx, label in enumerate(self.labels)
            if self._label_crop(label) in aliases
        ]

    def _try_load(self) -> None:
        model_path = self.model_dir / "model.tflite"
        labels_path = self.model_dir / "labels.json"
        meta_path = self.model_dir / "model_meta.json"
        if not (model_path.exists() and labels_path.exists()):
            return

        try:
            self.labels = self._read_labels(labels_path)
            if meta_path.exists():
                self.meta = json.loads(meta_path.read_text())
                self.img_size = int(self.meta.get("img_size", 224))
                self.trained = bool(self.meta.get("trained", False))
        except Exception as e:  # noqa: BLE001 — config errors should be visible in /health
            self.load_error = f"Failed to read model labels/metadata: {e}"
            return

        try:
            interpreter = tf.lite.Interpreter(model_path=str(model_path))
            interpreter.allocate_tensors()
        except Exception as e:  # noqa: BLE001 — surface a clear, actionable message
            msg = str(e)
            if "FULLY_CONNECTED" in msg or "builtin opcode" in msg:
                self.load_error = (
                    "model.tflite uses a newer TFLite op version than this runtime "
                    f"(TF {tf.__version__}) supports. It was likely exported with "
                    "quantization on a newer TensorFlow (e.g. Colab). Re-export the "
                    "model as float32 (no Optimize.DEFAULT) and try again. "
                    f"[{msg.splitlines()[0]}]"
                )
            else:
                self.load_error = f"Failed to load model.tflite: {msg.splitlines()[0]}"
            return

        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]
        self._interpreter = interpreter
        self._input_index = inp["index"]
        self._output_index = out["index"]
        self._input_dtype = inp["dtype"]
        self._input_quantization = inp.get("quantization", (0.0, 0))
        self.input_shape = [int(v) for v in inp["shape"].tolist()]
        self.output_shape = [int(v) for v in out["shape"].tolist()]
        self.output_classes = (
            int(np.prod(out["shape"][1:]))
            if len(out["shape"]) > 1
            else int(out["shape"][0])
        )

        if len(self.labels) != self.output_classes:
            self.load_error = (
                "labels.json does not match model.tflite output classes: "
                f"{len(self.labels)} labels for {self.output_classes} model outputs. "
                "Copy the labels.json exported from the same Colab training run as model.tflite."
            )
            self._interpreter = None
            return

        # Trust the model's own spatial input size.
        self.img_size = int(inp["shape"][1])
        self.loaded = True

    def _preprocess(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(
            (self.img_size, self.img_size)
        )
        arr = np.asarray(img, dtype=np.float32)  # [0,255]; model bakes in preprocessing

        if np.issubdtype(self._input_dtype, np.integer):
            scale, zero_point = self._input_quantization
            if scale:
                arr = np.round(arr / scale + zero_point)
            info = np.iinfo(self._input_dtype)
            arr = np.clip(arr, info.min, info.max).astype(self._input_dtype)
        else:
            arr = arr.astype(self._input_dtype)
        return np.expand_dims(arr, axis=0)

    def predict(self, image_bytes: bytes, crop_hint: str | None = None) -> dict:
        if not self.loaded or self._interpreter is None:
            raise RuntimeError("Model is not loaded.")

        x = self._preprocess(image_bytes)
        self._interpreter.set_tensor(self._input_index, x)
        self._interpreter.invoke()
        probs = (
            self._interpreter.get_tensor(self._output_index)
            .reshape(-1)
            .astype(np.float32)
        )

        # Ensure a probability distribution even if the model emits logits.
        if not np.isclose(probs.sum(), 1.0, atol=1e-2) or probs.min() < 0:
            e = np.exp(probs - probs.max())
            probs = e / e.sum()

        candidate_indices = self._crop_indices(crop_hint)
        if not candidate_indices:
            available = sorted({label.partition("___")[0] for label in self.labels})
            raise ValueError(
                f"Model has no classes for crop '{crop_hint}'. "
                "Train/export a model with that crop or select one of: "
                f"{', '.join(available)}."
            )

        if crop_hint:
            masked = np.full_like(probs, -np.inf)
            masked[candidate_indices] = probs[candidate_indices]
            top = int(np.argmax(masked))
            order = np.array(candidate_indices)[
                np.argsort(probs[candidate_indices])[::-1][:3]
            ]
        else:
            top = int(np.argmax(probs))
            order = np.argsort(probs)[::-1][:3]

        return {
            "label": self.labels[top],
            "confidence": float(probs[top]),
            "top3": [
                {"label": self.labels[int(i)], "confidence": float(probs[int(i)])}
                for i in order
            ],
        }
