"""
Bootstrap an architecture-correct but UNTRAINED model so the inference pipeline
is runnable immediately — before the PlantVillage dataset is downloaded/trained.

It builds the same MobileNetV2 classifier over the canonical 38 PlantVillage
classes (ImageNet base weights + randomly-initialized head), exports it to
TFLite, and writes labels.json / model_meta.json with "trained": false.

Predictions from this model are NOT meaningful — they exist only to prove the
end-to-end flow. Run `train.py` on real data for real accuracy.

Usage:
    cd ml-service
    ./.venv/bin/python bootstrap_model.py
"""
from __future__ import annotations

import json
import datetime as dt
from pathlib import Path

from app.model_def import build_model, to_tflite
from app.plantvillage_classes import IMG_SIZE, PLANTVILLAGE_CLASSES

OUT_DIR = Path(__file__).resolve().parent / "models"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    num_classes = len(PLANTVILLAGE_CLASSES)
    print(f"Building MobileNetV2 head over {num_classes} classes (untrained)…")

    model, _ = build_model(num_classes, IMG_SIZE)
    tflite_bytes = to_tflite(model)

    (OUT_DIR / "model.tflite").write_bytes(tflite_bytes)
    (OUT_DIR / "labels.json").write_text(json.dumps(PLANTVILLAGE_CLASSES, indent=2))
    (OUT_DIR / "model_meta.json").write_text(
        json.dumps(
            {
                "img_size": IMG_SIZE,
                "num_classes": num_classes,
                "trained": False,
                "source": "bootstrap_model.py",
                "created": dt.datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    size_kb = (OUT_DIR / "model.tflite").stat().st_size / 1024
    print(f"Wrote {OUT_DIR}/model.tflite ({size_kb:.0f} KB), labels.json, model_meta.json")
    print("⚠️  Untrained placeholder — run train.py on PlantVillage for real accuracy.")


if __name__ == "__main__":
    main()
