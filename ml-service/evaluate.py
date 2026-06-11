"""
Evaluate the model on a LABELED test set the model never trained on — the real
measure of whether predictions are correct.

Expects one subfolder per class, named exactly like the model's labels:
    test_set/
        Tomato___Late_blight/   *.jpg
        Potato___Early_blight/  *.jpg
        ...

Reports overall accuracy, top-3 accuracy, per-class accuracy, and the most
common confusions. (Pure numpy — no extra deps.)

Usage:
    cd ml-service
    ./.venv/bin/python evaluate.py --data-dir /path/to/test_set
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from app.inference import Classifier

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on a labeled test set")
    ap.add_argument("--data-dir", required=True, help="one folder per class")
    ap.add_argument("--limit-per-class", type=int, default=0,
                    help="cap images per class (0 = all) for a quick check")
    args = ap.parse_args()

    clf = Classifier()
    if not clf.loaded:
        raise SystemExit(
            clf.load_error or "No model loaded. Run bootstrap_model.py or train.py first."
        )
    if not clf.trained:
        print("⚠️  Model is UNTRAINED (placeholder) — expect ~random accuracy.\n")

    label_set = set(clf.labels)
    data_dir = Path(args.data_dir)
    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise SystemExit(f"No class subfolders found in {data_dir}")

    total = correct = top3_correct = 0
    per_class = defaultdict(lambda: [0, 0])      # label -> [correct, count]
    confusions = Counter()                        # (true, pred) -> count
    skipped = []

    for cdir in class_dirs:
        true_label = cdir.name
        if true_label not in label_set:
            skipped.append(true_label)
            continue
        images = [p for p in sorted(cdir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        if args.limit_per_class:
            images = images[: args.limit_per_class]

        for img in images:
            try:
                pred = clf.predict(img.read_bytes())
            except Exception as e:                # noqa: BLE001 — keep going on bad files
                print(f"  skip {img.name}: {e}")
                continue
            total += 1
            per_class[true_label][1] += 1
            top3 = [t["label"] for t in pred["top3"]]
            if pred["label"] == true_label:
                correct += 1
                top3_correct += 1
                per_class[true_label][0] += 1
            else:
                confusions[(true_label, pred["label"])] += 1
                if true_label in top3:
                    top3_correct += 1
        done = per_class[true_label][1]
        print(f"  {true_label:<45} {done} images")

    if total == 0:
        raise SystemExit("No labeled images matched the model's classes.")

    print("\n================ RESULTS ================")
    print(f"Images evaluated : {total}")
    print(f"Top-1 accuracy   : {correct/total*100:.2f}%  ({correct}/{total})")
    print(f"Top-3 accuracy   : {top3_correct/total*100:.2f}%")

    print("\nPer-class accuracy (worst first):")
    rows = [(lbl, c / n, n) for lbl, (c, n) in per_class.items() if n]
    for lbl, acc, n in sorted(rows, key=lambda r: r[1])[:15]:
        print(f"  {lbl:<45} {acc*100:5.1f}%  (n={n})")

    if confusions:
        print("\nMost common confusions (true -> predicted):")
        for (t, p), n in confusions.most_common(10):
            print(f"  {n:>4}x  {t}  ->  {p}")

    if skipped:
        print(f"\n⚠️  Skipped {len(skipped)} folder(s) not in model labels: "
              f"{', '.join(skipped[:5])}{'…' if len(skipped) > 5 else ''}")


if __name__ == "__main__":
    main()
