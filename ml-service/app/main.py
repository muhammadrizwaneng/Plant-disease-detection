"""
AgriTech ML service — real crop-disease inference.

Pipeline: upload image -> MobileNetV2 (TFLite) forward pass -> class + confidence
-> advisory (healthy => crop-improvement suggestions; diseased => medicine name,
dosage, and a picture URL).

Run:
    cd ml-service
    ./.venv/bin/uvicorn app.main:app --reload --port 8000

Needs a model in ml-service/models/ — produce it with `train.py` (real) or
`bootstrap_model.py` (untrained, makes the pipeline runnable now).
"""
from __future__ import annotations

import io
import os
import textwrap
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from app.inference import Classifier
from app.treatments import get_advisory

CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.45"))
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")

app = FastAPI(title="AgriTech ML Service", version="0.2.0")

# Load once at import (TFLite interpreter is cheap to keep resident).
classifier = Classifier()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "agritech-ml",
        "modelLoaded": classifier.loaded,
        "modelTrained": classifier.trained,
        "numClasses": len(classifier.labels),
        "imgSize": classifier.img_size,
        "inputShape": classifier.input_shape,
        "outputShape": classifier.output_shape,
        "outputClasses": classifier.output_classes,
        "modelSource": classifier.meta.get("source"),
        "supportedCrops": sorted({label.partition("___")[0] for label in classifier.labels}),
        "confidenceThreshold": CONFIDENCE_THRESHOLD,
        "loadError": classifier.load_error,
    }


def _image_url(treatment: dict) -> str:
    slug = treatment["imageSlug"]
    name = quote(treatment["medicineName"])
    return f"{PUBLIC_BASE_URL}/medicine-image/{slug}.png?name={name}"


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    crop: str | None = Form(default=None),  # accepted for API compatibility; model is crop-agnostic
) -> dict:
    if not classifier.loaded:
        detail = classifier.load_error or (
            "Model not loaded. Run train.py (real) or bootstrap_model.py "
            "to create ml-service/models/model.tflite."
        )
        raise HTTPException(status_code=503, detail=detail)

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    try:
        Image.open(io.BytesIO(contents)).verify()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    try:
        pred = classifier.predict(contents, crop_hint=crop)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    advisory = get_advisory(pred["label"])

    treatment = advisory["treatment"]
    if treatment is not None:
        treatment = {**treatment, "imageUrl": _image_url(treatment)}

    low_confidence = pred["confidence"] < CONFIDENCE_THRESHOLD
    status = "uncertain" if low_confidence else advisory["status"]

    response = {
        "label": pred["label"],
        "confidence": round(pred["confidence"], 4),
        "status": status,
        "disease": advisory["disease"],
        "crop": advisory["crop"],
        "condition": advisory["condition"],
        "severity": advisory["severity"],
        "advice": advisory["advice"],
        "suggestions": advisory["suggestions"],
        "treatment": None if low_confidence else treatment,
        "top3": pred["top3"],
        "modelTrained": classifier.trained,
        "safetyNote": advisory["safetyNote"],
    }

    if low_confidence:
        response["suggestions"] = [
            "Low confidence — retake a clear, well-lit close-up of a single affected leaf.",
            "Best guess shown below; do not apply treatment based on an uncertain result.",
        ]
    if not classifier.trained:
        response["warning"] = (
            "Model is NOT trained (placeholder weights). Predictions are not "
            "meaningful until you replace model.tflite, labels.json, and "
            "model_meta.json with artifacts from the same training run."
        )

    return response


@app.get("/medicine-image/{slug}.png")
def medicine_image(slug: str, name: str | None = None) -> Response:
    """Generate a labeled placeholder product image, so the app always has a
    picture to show. Replace with real product photos (static files / CDN) in
    production by changing PUBLIC_BASE_URL / serving this path statically."""
    title = name or slug.replace("-", " ").title()
    w, h = 480, 320
    img = Image.new("RGB", (w, h), (245, 247, 245))
    draw = ImageDraw.Draw(img)

    try:
        font_big = ImageFont.load_default(size=26)
        font_small = ImageFont.load_default(size=14)
    except TypeError:  # very old Pillow
        font_big = ImageFont.load_default()
        font_small = font_big

    draw.rectangle([0, 0, w, 56], fill=(34, 139, 34))
    draw.text((16, 16), "AgriTech — Recommended product", fill="white", font=font_small)

    y = 110
    for line in textwrap.wrap(title, width=22):
        draw.text((24, y), line, fill=(20, 20, 20), font=font_big)
        y += 34

    draw.text((16, h - 30), "Sample image — replace with real product photo",
              fill=(120, 120, 120), font=font_small)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")
