"""
Train the crop-disease classifier on the PlantVillage dataset (MobileNetV2
transfer learning), then export TFLite + labels.json for the ml-service.

Dataset (PlantVillage "New Plant Diseases Dataset", 38 classes). Get it from
Kaggle, e.g.:
    https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset
Arrange as one subfolder per class, e.g.:
    data/PlantVillage/
        Apple___Apple_scab/ *.jpg
        Apple___Black_rot/  *.jpg
        ...
(Class folder names become the labels, in the model's output order.)

Usage:
    cd ml-service
    ./.venv/bin/python train.py --data-dir data/PlantVillage \
        --epochs 8 --fine-tune-epochs 4 --batch-size 32

Training is compute-heavy — use a GPU (e.g. Google Colab) for real runs; on a
laptop CPU it is slow. The exported model.tflite + labels.json + model_meta.json
drop straight into ml-service/models/ and the API uses them with no code change.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import tensorflow as tf

from app.model_def import build_model, to_tflite


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AgriTech crop-disease classifier")
    p.add_argument("--data-dir", required=True, help="PlantVillage root (one folder per class)")
    p.add_argument("--out-dir", default="models", help="where to write the exported model")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=8, help="head-only training epochs")
    p.add_argument("--fine-tune-epochs", type=int, default=4, help="fine-tuning epochs")
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--unfreeze-layers", type=int, default=40, help="top base layers to fine-tune")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def make_datasets(args):
    common = dict(
        validation_split=args.val_split,
        seed=args.seed,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="categorical",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir, subset="training", **common
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir, subset="validation", **common
    )
    class_names = train_ds.class_names

    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augment",
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = (
        train_ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )
    val_ds = val_ds.prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_names = make_datasets(args)
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

    model, base = build_model(num_classes, args.img_size)

    # Phase 1 — train the new head only.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    print(f"\n== Phase 1: training head for {args.epochs} epochs ==")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    # Phase 2 — unfreeze the top of the base and fine-tune at a low LR.
    if args.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[: -args.unfreeze_layers]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        print(f"\n== Phase 2: fine-tuning top {args.unfreeze_layers} layers "
              f"for {args.fine_tune_epochs} epochs ==")
        model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs)

    # Export
    model.save(out_dir / "model.keras")
    (out_dir / "model.tflite").write_bytes(to_tflite(model))
    (out_dir / "labels.json").write_text(json.dumps(class_names, indent=2))
    (out_dir / "model_meta.json").write_text(
        json.dumps(
            {
                "img_size": args.img_size,
                "num_classes": num_classes,
                "trained": True,
                "source": "train.py",
                "created": dt.datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    print(f"\nExported model + labels.json + model_meta.json to {out_dir}/")


if __name__ == "__main__":
    main()
