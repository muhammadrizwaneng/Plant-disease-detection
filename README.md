# AgriTech — AI-Powered Crop Advisory + Marketplace (Backend)

An AI-driven platform that helps farmers detect crop diseases from photos, get
weather-based advice and yield predictions, and connect directly with buyers and
input suppliers — reducing dependence on middlemen. Built with a Pakistan-first
focus (Punjab/Lahore), designed to scale nationally and to other developing
markets.

> **This repository contains the backend API and the ML service.**
> The mobile/web client lives in a separate repository and talks to this API
> over HTTP/JSON.

> **Status:** Backend runs on Node.js (plain JavaScript, ESM). Disease detection
> is swappable via `ML_PROVIDER`:
> - **`remote`** → the Python **`ml-service`** runs a **real MobileNetV2 (TFLite)**
>   classifier and returns disease + confidence + advice + (if diseased) a
>   **medicine with picture**, or (if healthy) crop-improvement suggestions.
> - **`mock`** (default) → a fast, dependency-free Node stand-in over a
>   wheat/rice/cotton knowledge base (same response shape; not a real model).
>
> The ML model's *architecture and inference are real*; **accuracy requires
> training on PlantVillage** (`ml-service/train.py`). A bootstrap exporter makes
> the pipeline runnable before training — see [`ml-service/`](ml-service/).

## Repository layout

```
AgriTech/
├── backend/      Node.js (JavaScript, ESM) + Express API — core of the MVP
├── ml-service/   Python FastAPI + MobileNetV2/TFLite disease classifier
└── docs/         Architecture and design docs
```

## MVP scope

1. **Crop disease detection** — client uploads a leaf/crop photo → real model →
   disease + confidence; healthy ⇒ improvement suggestions, diseased ⇒ medicine
   (name, dosage) **with a product picture**.
2. **Marketplace** — list produce/inputs, browse listings (farmer ↔ buyer ↔ supplier).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design, roadmap, and
how the swappable ML interface works.

## Quick start

```bash
cd backend
npm install
cp .env.example .env
npm run dev          # starts API on http://localhost:4000 (auto-reload)
```

Sanity-check it:

```bash
curl http://localhost:4000/api/health
curl http://localhost:4000/api/marketplace/listings

# disease detection (multipart upload)
curl -F "image=@/path/to/leaf.jpg;type=image/jpeg" -F "crop=wheat" \
     http://localhost:4000/api/diagnosis
```

Run the tests:

```bash
cd backend
npm test             # node --test (no build step)
```

## Run the real model (ml-service)

```bash
cd ml-service
python3.12 -m venv .venv                               # one-time
./.venv/bin/python -m pip install -r requirements.txt  # includes tensorflow
./.venv/bin/python bootstrap_model.py                  # runnable (untrained) model
./.venv/bin/uvicorn app.main:app --port 8000

# point the backend at it (in another shell)
cd backend
ML_PROVIDER=remote ML_SERVICE_URL=http://localhost:8000 npm run dev
```

For real accuracy, train on PlantVillage with `ml-service/train.py` (see
[ml-service/README.md](ml-service/README.md)).

## API endpoints

| Method | Path                            | Description                                           |
|--------|---------------------------------|-------------------------------------------------------|
| GET    | `/api/health`                   | Liveness + active ML provider                         |
| POST   | `/api/diagnosis`                | Image → disease + confidence + advice; medicine+pic if diseased, suggestions if healthy |
| GET    | `/api/marketplace/listings`     | Browse listings (newest first)                        |
| POST   | `/api/marketplace/listings`     | Create a listing                                      |

## Tech stack

| Layer    | Choice                                                       |
|----------|--------------------------------------------------------------|
| Backend  | Node.js + Express (plain JavaScript, ESM)                    |
| ML       | Python FastAPI + MobileNetV2/TFLite (TensorFlow 2.16)        |
| Data     | In-memory store now → PostgreSQL (planned)                   |
| Payments | JazzCash / Easypaisa / Raast (planned)                       |

> The mobile client (React Native) is intentionally **not** in this repo.

## Roadmap

- [x] Runnable backend (plain JS, ESM)
- [x] Disease detection endpoint (swappable mock/real interface)
- [x] Real MobileNetV2/TFLite ml-service (inference + medicine-with-picture)
- [x] Marketplace listings (in-memory)
- [ ] Train MobileNetV2 on PlantVillage for production accuracy
- [ ] Add wheat/rice/cotton datasets (not in PlantVillage)
- [ ] PostgreSQL persistence
- [ ] Auth (farmers/buyers/suppliers)
- [ ] Weather API integration + advisories
- [ ] Urdu/English localization
- [ ] Payment integration (JazzCash/Easypaisa/Raast)
