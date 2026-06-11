"""
Spot-check the model on a single image: prints the predicted disease,
confidence, top-3 classes, and the advisory (medicine / suggestions).

Usage:
    cd ml-service
    ./.venv/bin/python predict_image.py /path/to/leaf.jpg
    ./.venv/bin/python predict_image.py /path/to/leaf.jpg --expected Tomato___Late_blight
"""
from __future__ import annotations

import argparse
from pathlib import Path

from app.inference import Classifier
from app.treatments import get_advisory


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict a single image")
    ap.add_argument("image", help="path to a leaf/crop photo")
    ap.add_argument("--expected", help="true label, to print a PASS/FAIL", default=None)
    args = ap.parse_args()

    clf = Classifier()
    if not clf.loaded:
        raise SystemExit(
            clf.load_error or "No model loaded. Run bootstrap_model.py or train.py first."
        )
    if not clf.trained:
        print("⚠️  Model is UNTRAINED (placeholder) — predictions are not meaningful.\n")

    image_bytes = Path(args.image).read_bytes()
    pred = clf.predict(image_bytes)
    adv = get_advisory(pred["label"])

    print(f"Image      : {args.image}")
    print(f"Prediction : {pred['label']}  ({pred['confidence']*100:.1f}% confidence)")
    print(f"Status     : {adv['status']}  |  {adv['disease']}")
    print("Top-3      :")
    for t in pred["top3"]:
        print(f"   - {t['label']:<45} {t['confidence']*100:5.1f}%")

    if adv["treatment"]:
        t = adv["treatment"]
        print(f"Medicine   : {t['medicineName']}  ({t['activeIngredient']}; {t['dosage']})")
    if adv["suggestions"]:
        print("Suggestions:")
        for s in adv["suggestions"]:
            print(f"   - {s}")

    if args.expected:
        ok = pred["label"] == args.expected
        print(f"\nExpected   : {args.expected}")
        print("Result     : " + ("✅ PASS" if ok else "❌ FAIL"))


if __name__ == "__main__":
    main()
