# AgriTech — Architecture & Design

## 1. Vision

Help farmers improve productivity and market access through:

- **AI crop disease detection** from uploaded photos.
- **Advisory** — weather-based guidance and (later) yield prediction.
- **Marketplace** — direct farmer ↔ buyer ↔ supplier connections, cutting out
  middlemen.

Pakistan-first (Punjab/Lahore), built to scale nationally and beyond. Crops of
first interest: **wheat, rice, cotton**.

## 2. System overview

The mobile/web client lives in a **separate repository**; this repo is the
backend API plus the (future) ML service.

```
┌─────────────────┐        HTTPS / JSON        ┌──────────────────────┐
│  Client app     │  ───────────────────────▶  │   Backend API        │
│  (separate repo:│                            │   (Node, JS/ESM,     │
│   React Native) │  ◀───────────────────────  │    Express)          │
└─────────────────┘                            └──────────┬───────────┘
                                                          │
                          ┌───────────────────────────────┼───────────────────┐
                          │                                │                   │
                   ┌──────▼───────┐              ┌─────────▼────────┐   ┌──────▼──────┐
                   │ Disease      │              │  Marketplace     │   │  Data store │
                   │ detection    │              │  service         │   │  (in-memory │
                   │ service      │              │                  │   │   → Postgres)│
                   │ (swappable)  │              └──────────────────┘   └─────────────┘
                   └──────┬───────┘
                          │ HTTP (future)
                   ┌──────▼─────────────┐
                   │ ml-service         │
                   │ (Python FastAPI +  │
                   │  TensorFlow)       │   ← not yet wired; mock predictor used today
                   └────────────────────┘
```

## 3. Components

### 3.1 Backend (`backend/`)
Node.js + Express, written in plain JavaScript (ESM) — no build step. The core
of the MVP and the only piece required to run the full flow today. Domain shapes
are documented with JSDoc typedefs in `backend/src/types.js`.

Routes:
- `GET  /api/health` — liveness + which ML provider is active.
- `POST /api/diagnosis` — accepts an image, returns disease prediction + advice.
- `GET  /api/marketplace/listings` — browse listings.
- `POST /api/marketplace/listings` — create a listing.

### 3.2 Disease detection service (`backend/src/services/diseaseDetection.js`)
Both detectors expose the same contract — `predict(input) -> DiagnosisResult` —
so the implementation is swappable (JS has no interfaces; this is the documented
shape):

```js
// input:  { image: Buffer, cropHint?: string }
// output: Promise<DiagnosisResult>   // see backend/src/types.js
detector.predict(input)
```

- **`RemoteMlDetector` (production path, `ML_PROVIDER=remote`):** POSTs the image
  to the Python `ml-service` (real MobileNetV2 inference) and maps the response
  onto `DiagnosisResult`.
- **`MockDiseaseDetector` (dev stand-in, `ML_PROVIDER=mock`):** no Python needed;
  deterministically hashes the image to pick from a wheat/rice/cotton knowledge
  base. Returns the same enriched shape (including a treatment whose picture is
  served by the ml-service's `/medicine-image` endpoint). Not a real model.

Selection is driven by the `ML_PROVIDER` env var (`mock` | `remote`).

### 3.3 ML service (`ml-service/`)
Python 3.12 FastAPI app (venv at `ml-service/.venv`) doing **real inference**:
a **MobileNetV2** transfer-learning classifier exported to **TFLite**, loaded by
`app/inference.py`, run as an actual forward pass + softmax. The advisory layer
(`app/treatments.py`) maps the predicted class to either crop-improvement
suggestions (healthy) or a medicine + dosage + product picture (diseased); a
confidence threshold yields `uncertain` for low-confidence predictions.

Model lifecycle:
- `train.py` — MobileNetV2 transfer learning on **PlantVillage** (38 classes;
  apple/corn/grape/potato/tomato/… — note: **no wheat/rice/cotton**), two-phase
  (head then fine-tune), exports `models/model.tflite` + `labels.json` +
  `model_meta.json`.
- `bootstrap_model.py` — exports an *untrained* architecture-correct model so the
  pipeline runs before any training (`"trained": false`; `/predict` flags a
  warning). Swapping in a trained model needs no code or contract change.

The backend reaches it when `ML_PROVIDER=remote`. See `ml-service/README.md`.

> The mobile/web client is **not** part of this repository — it is a separate
> codebase (React Native) that consumes the API above.

## 4. Data model (MVP, in-memory → Postgres)

```
Listing {
  id: string
  type: "produce" | "input"        // farmer selling produce, or supplier selling inputs
  title: string
  crop: string                     // e.g. "wheat"
  quantity: string                 // e.g. "500 kg"
  pricePkr: number
  location: string                 // e.g. "Lahore, Punjab"
  contact: string
  createdAt: ISO string
}

DiagnosisResult {
  id: string
  label: string | null             // raw model class (remote only)
  status: "healthy" | "diseased" | "uncertain"
  disease: string
  confidence: number               // 0..1
  crop: string | null
  condition: string | null
  severity: "low" | "moderate" | "high"
  advice: string[]                 // management steps (diseased)
  suggestions: string[]            // crop-improvement tips (healthy/uncertain)
  treatment: {                     // null when healthy/uncertain
    medicineName: string
    activeIngredient: string
    dosage: string
    imageUrl: string               // picture of the recommended product
  } | null
  top3: { label: string, confidence: number }[]
  modelTrained: boolean            // false while running the untrained placeholder
  safetyNote: string
  provider: "mock" | "remote"
  createdAt: ISO string
}
```

When we move to PostgreSQL we'll introduce Prisma and add `User`
(farmer/buyer/supplier roles), `Farm`, and `Order`.

## 5. Roadmap (phased)

**Phase 1 — MVP (now)**
- Runnable backend, mock disease detection, marketplace listings, mobile shell.

**Phase 2 — Real intelligence & persistence**
- Python `ml-service` with a trained model; PostgreSQL + Prisma; auth + roles.

**Phase 3 — Advisory & localization**
- Weather API integration, yield prediction, Urdu/English i18n, push notifications.

**Phase 4 — Commerce & fintech**
- Payments (JazzCash/Easypaisa/Raast), orders/escrow, AI credit scoring from farm
  data, optional IoT soil sensors.

## 6. Key decisions & rationale

- **Swappable ML interface first.** Lets us ship and demo the full UX immediately
  with a mock, then upgrade to a real model without touching the API or app.
- **Node backend, Python only for ML.** Matches the chosen stack; keeps the app
  and API in one language while isolating heavy ML deps in their own service.
- **In-memory store for MVP.** Zero setup to demo; clean repository interface so
  swapping to Postgres is contained.
- **PKR + location-aware listings.** Built for the local market from day one.
