"""
Advisory knowledge base: maps a predicted PlantVillage class label to an
actionable advisory.

- Disease label  -> status "diseased": cultural advice + a recommended treatment
  (medicine name, active ingredient, dosage) and an image slug for its picture.
- "*___healthy"  -> status "healthy": crop-improvement suggestions, no medicine.

⚠️ Treatment recommendations are general guidance for demonstration. Real
deployments must source product/dosage data from a vetted agronomy authority and
follow local regulations and label instructions. Nothing here is a substitute
for a qualified agronomist.
"""
from __future__ import annotations

import re
from typing import Optional, TypedDict


class Treatment(TypedDict):
    medicineName: str
    activeIngredient: str
    dosage: str
    imageSlug: str


class Advisory(TypedDict):
    status: str  # "healthy" | "diseased"
    crop: str
    condition: str
    disease: str
    severity: str  # "low" | "moderate" | "high"
    advice: list[str]
    suggestions: list[str]
    treatment: Optional[Treatment]
    safetyNote: str


SAFETY_NOTE = (
    "General guidance only. Read and follow the product label, observe local "
    "regulations and pre-harvest intervals, and consult a local agronomist "
    "before applying any chemical."
)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _pretty(part: str) -> str:
    return re.sub(r"\s+", " ", part.replace("_", " ")).strip()


def _split_label(label: str) -> tuple[str, str]:
    """Support PlantVillage labels plus common custom Colab label styles."""
    label = label.strip()
    if "___" in label:
        crop_raw, _, cond_raw = label.partition("___")
        return _pretty(crop_raw), _pretty(cond_raw)

    for separator in ("__", " - ", ":", "/"):
        if separator in label:
            crop_raw, cond_raw = label.split(separator, 1)
            return _pretty(crop_raw), _pretty(cond_raw)

    condition = _pretty(label)
    return "Unknown crop", condition or "Unknown"


# crop key (lowercased pretty crop) -> improvement suggestions for a healthy plant
HEALTHY_SUGGESTIONS: dict[str, list[str]] = {
    "tomato": [
        "Stake or cage plants and prune lower leaves to improve airflow.",
        "Water at the base in the morning; avoid wetting foliage.",
        "Feed with a balanced fertilizer; add calcium to prevent blossom-end rot.",
    ],
    "potato": [
        "Hill soil around stems to protect developing tubers from light and pests.",
        "Maintain even moisture; avoid waterlogging.",
        "Rotate out of the same field with non-solanaceous crops next season.",
    ],
    "corn (maize)": [
        "Ensure adequate nitrogen at the V6–V8 growth stage.",
        "Keep weed pressure low early; scout for borers and rust weekly.",
    ],
    "apple": [
        "Prune for an open canopy to improve light and air penetration.",
        "Maintain a balanced nutrition and irrigation program through fruit set.",
    ],
    "grape": [
        "Manage canopy and leaf-pull around clusters for airflow.",
        "Keep a preventive schedule during humid spells.",
    ],
    "wheat": [
        "Scout fields weekly from tillering through heading; photograph new spots early.",
        "Avoid excess nitrogen fertilizer, which increases susceptibility to rusts and mildew.",
        "Use certified seed and rotate fields with non-cereal crops each season.",
    ],
    "rice": [
        "Maintain balanced fertilization; avoid late-season nitrogen surges.",
        "Drain fields intermittently to reduce humidity and fungal pressure.",
        "Use certified, disease-free planting material and blast-resistant varieties.",
    ],
    "cotton": [
        "Scout for whiteflies and bollworms weekly from emergence.",
        "Maintain balanced irrigation and avoid waterlogging.",
        "Use certified seed and CLCuV-tolerant varieties to reduce virus risk.",
    ],
}

DEFAULT_HEALTHY_SUGGESTIONS = [
    "Plant looks healthy. Keep scouting weekly and photograph new symptoms early.",
    "Maintain balanced nutrition, consistent irrigation, and good field sanitation.",
    "Rotate crops and use certified, disease-free planting material next season.",
]


def _t(medicine: str, active: str, dosage: str) -> Treatment:
    return {
        "medicineName": medicine,
        "activeIngredient": active,
        "dosage": dosage,
        "imageSlug": _slug(medicine),
    }


# Disease label -> (severity, cultural advice list, treatment | None).
# treatment is None for diseases with no effective chemical cure (cultural/vector control only).
_DISEASE_DB: dict[str, tuple[str, list[str], Optional[Treatment]]] = {
    "Apple___Apple_scab": (
        "moderate",
        ["Rake and destroy fallen leaves to cut overwintering inoculum.",
         "Apply at green-tip and repeat through primary scab season."],
        _t("Captan 50 WP", "Captan", "2–2.5 g/L water, 7–10 day intervals"),
    ),
    "Apple___Black_rot": (
        "moderate",
        ["Prune out cankers and mummified fruit; destroy prunings.",
         "Begin sprays at petal fall."],
        _t("Topsin-M (Thiophanate-methyl)", "Thiophanate-methyl", "0.7 g/L, 10–14 day intervals"),
    ),
    "Apple___Cedar_apple_rust": (
        "moderate",
        ["Remove nearby junipers/galls where practical.",
         "Spray from pink bud through early summer."],
        _t("Rally 40 WSP (Myclobutanil)", "Myclobutanil", "0.3 g/L, 7–10 day intervals"),
    ),
    "Cherry_(including_sour)___Powdery_mildew": (
        "moderate",
        ["Improve airflow; avoid excess nitrogen.",
         "Start at shuck fall and continue in humid weather."],
        _t("Sulphur 80 WP", "Sulphur", "2–3 g/L, 7–10 day intervals"),
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": (
        "high",
        ["Rotate and bury residue; choose resistant hybrids.",
         "Spray at first lesions, especially before tasseling."],
        _t("Quadris (Azoxystrobin)", "Azoxystrobin", "0.5–1.0 ml/L, as labeled"),
    ),
    "Corn_(maize)___Common_rust_": (
        "moderate",
        ["Plant resistant hybrids; scout from V8 onward.",
         "Spray if rust appears before/at tasseling on susceptible hybrids."],
        _t("Tilt (Propiconazole)", "Propiconazole", "1 ml/L, as labeled"),
    ),
    "Corn_(maize)___Northern_Leaf_Blight": (
        "high",
        ["Use resistant hybrids and crop rotation; bury residue.",
         "Apply at first lesions on the ear leaf."],
        _t("Quilt (Azoxystrobin + Propiconazole)", "Azoxystrobin + Propiconazole", "1 ml/L, as labeled"),
    ),
    "Grape___Black_rot": (
        "high",
        ["Remove mummies and infected canes; improve canopy airflow.",
         "Protect from early shoot growth through fruit set."],
        _t("Mancozeb 75 WP", "Mancozeb", "2–2.5 g/L, 7–10 day intervals"),
    ),
    "Grape___Esca_(Black_Measles)": (
        "high",
        ["No reliable chemical cure. Prune out and destroy affected wood.",
         "Protect large pruning wounds; avoid vine stress."],
        None,
    ),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": (
        "moderate",
        ["Improve airflow; remove infected leaves and debris.",
         "Apply protectant fungicide during humid periods."],
        _t("Copper Oxychloride 50 WP", "Copper oxychloride", "3 g/L, 7–10 day intervals"),
    ),
    "Orange___Haunglongbing_(Citrus_greening)": (
        "high",
        ["No cure. Remove and destroy infected trees promptly.",
         "Control the Asian citrus psyllid vector; use certified clean nursery stock."],
        _t("Confidor (Imidacloprid) — for psyllid vector", "Imidacloprid", "0.3–0.5 ml/L, as labeled"),
    ),
    "Peach___Bacterial_spot": (
        "moderate",
        ["Plant resistant varieties; avoid overhead irrigation.",
         "Apply copper at low rates from petal fall (watch for phytotoxicity)."],
        _t("Copper Hydroxide (Kocide)", "Copper hydroxide", "1.5–2 g/L, as labeled"),
    ),
    "Pepper,_bell___Bacterial_spot": (
        "moderate",
        ["Use disease-free seed; avoid working plants when wet.",
         "Tank-mix copper with mancozeb for better suppression."],
        _t("Copper Oxychloride + Mancozeb", "Copper oxychloride + Mancozeb", "3 g/L, 7 day intervals"),
    ),
    "Potato___Early_blight": (
        "moderate",
        ["Maintain plant vigor and balanced nitrogen.",
         "Begin sprays at first spots; repeat on a 7–10 day schedule."],
        _t("Daconil (Chlorothalonil)", "Chlorothalonil", "2 g/L, 7–10 day intervals"),
    ),
    "Potato___Late_blight": (
        "high",
        ["Destroy cull piles and volunteers; avoid prolonged leaf wetness.",
         "Switch to a systemic fungicide under high disease pressure."],
        _t("Ridomil Gold MZ (Metalaxyl + Mancozeb)", "Metalaxyl-M + Mancozeb", "2.5 g/L, 7 day intervals"),
    ),
    "Squash___Powdery_mildew": (
        "moderate",
        ["Plant resistant varieties; space for airflow.",
         "Start at first signs; rotate fungicide modes of action."],
        _t("Potassium Bicarbonate (or Sulphur)", "Potassium bicarbonate", "5 g/L, 7 day intervals"),
    ),
    "Strawberry___Leaf_scorch": (
        "moderate",
        ["Renovate beds; remove old infected leaves after harvest.",
         "Improve airflow and avoid overhead watering."],
        _t("Captan 50 WP", "Captan", "2 g/L, 10 day intervals"),
    ),
    "Tomato___Bacterial_spot": (
        "moderate",
        ["Use certified seed; rotate; avoid handling wet plants.",
         "Apply copper-based bactericide preventively."],
        _t("Copper Oxychloride 50 WP", "Copper oxychloride", "3 g/L, 7 day intervals"),
    ),
    "Tomato___Early_blight": (
        "moderate",
        ["Mulch to reduce soil splash; remove lower infected leaves.",
         "Begin protectant sprays at first lesions."],
        _t("Daconil (Chlorothalonil)", "Chlorothalonil", "2 g/L, 7–10 day intervals"),
    ),
    "Tomato___Late_blight": (
        "high",
        ["Remove and destroy infected plants immediately.",
         "Avoid leaf wetness; use a systemic under high pressure."],
        _t("Ridomil Gold MZ (Metalaxyl + Mancozeb)", "Metalaxyl-M + Mancozeb", "2.5 g/L, 7 day intervals"),
    ),
    "Tomato___Leaf_Mold": (
        "moderate",
        ["Increase ventilation (especially under cover); lower humidity.",
         "Apply protectant fungicide and remove affected leaves."],
        _t("Daconil (Chlorothalonil)", "Chlorothalonil", "2 g/L, 7–10 day intervals"),
    ),
    "Tomato___Septoria_leaf_spot": (
        "moderate",
        ["Remove infected lower leaves; mulch to limit splash.",
         "Maintain a protectant spray schedule in wet weather."],
        _t("Mancozeb 75 WP", "Mancozeb", "2–2.5 g/L, 7–10 day intervals"),
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "moderate",
        ["Hose down foliage; conserve predatory mites; avoid dusty conditions.",
         "Treat hotspots early before webbing spreads."],
        _t("Abamectin (Vertimec)", "Abamectin", "0.5 ml/L, repeat after 7 days"),
    ),
    "Tomato___Target_Spot": (
        "moderate",
        ["Improve airflow; remove crop debris.",
         "Rotate strobilurin and protectant fungicides."],
        _t("Amistar (Azoxystrobin)", "Azoxystrobin", "1 ml/L, as labeled"),
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "high",
        ["No cure for the virus. Remove and destroy infected plants.",
         "Control whitefly vectors and use TYLCV-resistant varieties."],
        _t("Confidor (Imidacloprid) — for whitefly vector", "Imidacloprid", "0.3–0.5 ml/L, as labeled"),
    ),
    "Tomato___Tomato_mosaic_virus": (
        "high",
        ["No chemical cure. Remove infected plants; disinfect tools and hands.",
         "Use resistant varieties and certified virus-free seed."],
        None,
    ),

    # ── WHEAT ──────────────────────────────────────────────────────────────────
    "Wheat___Leaf_rust": (
        "high",
        ["Apply fungicide at first rust pustules; do not delay.",
         "Remove volunteer wheat between seasons to break the disease cycle.",
         "Prefer rust-resistant varieties in the next sowing season."],
        _t("Tilt (Propiconazole)", "Propiconazole", "1 ml/L water, repeat after 15 days"),
    ),
    "Wheat___Stripe_rust": (
        "high",
        ["Apply fungicide at first pustule — prioritise at flag-leaf stage.",
         "Early epidemics can cause >50% yield loss; do not delay spraying.",
         "Grow resistant varieties and scout from tillering onward."],
        _t("Tilt (Propiconazole)", "Propiconazole", "1 ml/L water, 14-day intervals"),
    ),
    "Wheat___Yellow_rust": (
        "high",
        ["Same management as stripe rust — apply propiconazole at first pustule.",
         "Scout cool, humid areas of the field first where yellow rust starts."],
        _t("Tilt (Propiconazole)", "Propiconazole", "1 ml/L water, 14-day intervals"),
    ),
    "Wheat___Brown_rust": (
        "high",
        ["Spray at first lesion; repeat if disease spreads under warm, moist conditions.",
         "Choose resistant varieties for the next sowing cycle."],
        _t("Tilt (Propiconazole)", "Propiconazole", "1 ml/L water, 14-day intervals"),
    ),
    "Wheat___Septoria": (
        "moderate",
        ["Remove infected stubble; avoid late-season nitrogen excess.",
         "Apply fungicide at first lesion and repeat on 10–14 day intervals in wet weather."],
        _t("Opus (Epoxiconazole)", "Epoxiconazole", "0.8 ml/L water, 10–14 day intervals"),
    ),
    "Wheat___Powdery_mildew": (
        "moderate",
        ["Avoid dense sowing and excess nitrogen, which increase susceptibility.",
         "Apply sulphur-based fungicide at first signs; improve airflow."],
        _t("Sulphur 80 WP", "Sulphur", "2–3 g/L water, 7–10 day intervals"),
    ),
    "Wheat___Loose_smut": (
        "moderate",
        ["No in-season foliar control — prevention is the only option.",
         "Treat seed with a systemic fungicide before next sowing."],
        _t("Raxil (Tebuconazole) — seed treatment", "Tebuconazole", "2 g/kg seed before sowing"),
    ),

    # ── RICE ───────────────────────────────────────────────────────────────────
    "Rice___Bacterial_leaf_blight": (
        "moderate",
        ["Use certified seed and balanced fertilization; drain fields where possible.",
         "Avoid clipping leaf tips during transplanting — wounds allow bacteria in."],
        _t("Copper Oxychloride 50 WP", "Copper oxychloride", "3 g/L water, repeat after 10 days"),
    ),
    "Rice___Brown_spot": (
        "moderate",
        ["Maintain balanced potassium nutrition; avoid water stress at tillering.",
         "Apply fungicide at early heading for severe cases."],
        _t("Mancozeb 75 WP", "Mancozeb", "2.5 g/L water, 7–10 day intervals"),
    ),
    "Rice___Leaf_smut": (
        "low",
        ["Treat seed before sowing to reduce inoculum carried to the next crop.",
         "Remove and destroy infected panicles in heavily affected fields."],
        _t("Propiconazole (Tilt)", "Propiconazole", "1 ml/L water, at panicle initiation"),
    ),

    # ── COTTON ─────────────────────────────────────────────────────────────────
    "Cotton___Leaf_curl_virus": (
        "high",
        ["No chemical cure — control whitefly vectors immediately and consistently.",
         "Rogue out infected plants early; sow CLCuV-tolerant varieties; avoid late sowing."],
        _t("Confidor (Imidacloprid) — for whitefly vector", "Imidacloprid", "0.3–0.5 ml/L water, as labeled"),
    ),
    "Cotton___Bacterial_blight": (
        "moderate",
        ["Treat seed before sowing; avoid overhead irrigation that splashes bacteria.",
         "Remove and burn infected crop residue after harvest."],
        _t("Copper Oxychloride 50 WP", "Copper oxychloride", "3 g/L water, 7–10 day intervals"),
    ),
    "Cotton___Fusarium_wilt": (
        "high",
        ["No in-season chemical cure. Remove and destroy wilted plants; avoid waterlogging.",
         "Use wilt-resistant cotton varieties and practice crop rotation next season."],
        None,
    ),
    "Cotton___Diseased": (
        "moderate",
        ["Scout regularly; remove and destroy heavily infected plant parts.",
         "Consult a local agronomist to confirm the specific disease before treating."],
        None,
    ),
}


def get_advisory(label: str) -> Advisory:
    """Build the advisory for a predicted class label."""
    crop, condition = _split_label(label)

    if condition.lower() == "healthy" or "healthy" in condition.lower():
        suggestions = HEALTHY_SUGGESTIONS.get(crop.lower(), DEFAULT_HEALTHY_SUGGESTIONS)
        return {
            "status": "healthy",
            "crop": crop,
            "condition": "Healthy",
            "disease": "Healthy — no disease detected",
            "severity": "low",
            "advice": ["No treatment needed."],
            "suggestions": suggestions,
            "treatment": None,
            "safetyNote": SAFETY_NOTE,
        }

    entry = _DISEASE_DB.get(label)
    if entry is None:
        # Robust fallback for any label not explicitly curated.
        return {
            "status": "diseased",
            "crop": crop,
            "condition": condition,
            "disease": f"{crop} — {condition}",
            "severity": "moderate",
            "advice": [
                "Isolate or remove heavily affected tissue and improve airflow.",
                "Consult a local agronomist for a product registered for this crop/disease.",
            ],
            "suggestions": [],
            "treatment": None,
            "safetyNote": SAFETY_NOTE,
        }

    severity, advice, treatment = entry
    return {
        "status": "diseased",
        "crop": crop,
        "condition": condition,
        "disease": f"{crop} — {condition}",
        "severity": severity,
        "advice": advice,
        "suggestions": [],
        "treatment": treatment,
        "safetyNote": SAFETY_NOTE,
    }
