# ml-service (Python FastAPI + TensorFlow)

Real crop-disease inference for AgriTech. An uploaded leaf photo runs through a
**MobileNetV2** classifier (TFLite) and the service returns the predicted class,
confidence, and an advisory:

- **Healthy** → crop-improvement suggestions, no medicine.
- **Diseased** → management advice + a **treatment** (medicine name, active
  ingredient, dosage) and a **picture** of the product.
- **Uncertain** (confidence below threshold) → asks for a clearer photo and
  withholds any treatment recommendation.

> Runs on Python 3.12 (Homebrew), venv at `ml-service/.venv`. The Node backend
> calls it when `ML_PROVIDER=remote`.

## Model: real architecture, training required for accuracy

- **Architecture/inference are real** — MobileNetV2 transfer-learning model,
  exported to TFLite, loaded by `app/inference.py`, real forward pass + softmax.
- **Accuracy needs training.** `bootstrap_model.py` exports an *untrained*
  model (ImageNet base + random head) so the pipeline runs immediately; its
  predictions are not meaningful (`model_meta.json: "trained": false`, and
  `/predict` returns a `warning`). Run `train.py` on PlantVillage for real
  accuracy.

### Dataset note (important)
The **PlantVillage** dataset (38 classes) covers apple, cherry, corn, grape,
orange, peach, pepper, potato, squash, strawberry, tomato, etc. — it does **not**
include wheat/rice/cotton. So this model targets PlantVillage crops; the Node
mock (`ML_PROVIDER=mock`) covers the Pakistan crops (wheat/rice/cotton) for now.
To diagnose those for real, gather a labeled dataset for them and add their
folders to training (the pipeline derives classes from the data directory).

## Setup

```bash
cd ml-service
python3.12 -m venv .venv                              # one-time
./.venv/bin/python -m pip install -r requirements.txt # includes tensorflow==2.16.2
```

## Make a model runnable now (no dataset)

```bash
./.venv/bin/python bootstrap_model.py     # writes models/{model.tflite,labels.json,model_meta.json}
```

## Train for real (needs the dataset; use a GPU/Colab)

**Easiest — Google Colab (free GPU):** open
[`notebooks/train_plantvillage_colab.ipynb`](notebooks/train_plantvillage_colab.ipynb)
in Colab, set the runtime to GPU, and run all cells. It downloads PlantVillage
from Kaggle, trains, and downloads `model.tflite` + `labels.json` +
`model_meta.json` for you to unzip into `models/`.

**Locally with the CLI** (if you have the dataset + a capable machine): download
PlantVillage (Kaggle "New Plant Diseases Dataset"), arranged one folder per class
under `data/PlantVillage/`, then:

```bash
./.venv/bin/python train.py --data-dir data/PlantVillage \
    --epochs 8 --fine-tune-epochs 4 --batch-size 32
```

Either way you get `models/model.tflite` + `labels.json` + `model_meta.json`
(`"trained": true`). No API changes needed — restart the service.

## Run

```bash
./.venv/bin/uvicorn app.main:app --reload --port 8000
```

## Testing the model — is it correct?

Three levels, from quickest to most rigorous:

**1. Spot-check one image** (`predict_image.py`)

```bash
./.venv/bin/python predict_image.py path/to/leaf.jpg
./.venv/bin/python predict_image.py path/to/leaf.jpg --expected Tomato___Late_blight  # prints PASS/FAIL
```

**2. Measure accuracy on a labeled test set** (`evaluate.py`) — the real answer.
Point it at a folder the model never trained on, one subfolder per class (named
exactly like the model's labels):

```bash
./.venv/bin/python evaluate.py --data-dir path/to/test_set
# Top-1 / Top-3 accuracy, per-class accuracy (worst first), most common confusions
```

> The PlantVillage Kaggle download includes `valid/` and `test/` folders — use
> one of those (the model trains only on `train/`). Per-class recall matters more
> than overall accuracy: a disease with low recall is one you're missing.

**3. Right after training (Colab):** the training cell prints `val_accuracy` each
epoch, and step 8 of the notebook prints a full `classification_report` +
confusion matrix.

**API smoke test** (service running):

```bash
curl http://localhost:8000/health        # modelLoaded / modelTrained
curl -F "image=@leaf.jpg;type=image/jpeg" http://localhost:8000/predict
```

> With the **untrained** bootstrap model these tools run but report ~random
> accuracy (≈1/38) and `/predict` returns a `warning` — that's expected. Real
> numbers come after training.

## Endpoints

| Method | Path                          | Description                                        |
|--------|-------------------------------|----------------------------------------------------|
| GET    | `/health`                     | Model loaded? trained? class count, img size       |
| POST   | `/predict`                    | `image` (+ optional `crop`) → diagnosis + advisory |
| GET    | `/medicine-image/{slug}.png`  | Generated placeholder product picture (`?name=`)   |

```bash
curl http://localhost:8000/health
curl -F "image=@/path/to/leaf.jpg;type=image/jpeg" http://localhost:8000/predict
```

## Config (env)

| Var                   | Default                  | Meaning                                  |
|-----------------------|--------------------------|------------------------------------------|
| `MODEL_DIR`           | `ml-service/models`      | Where model.tflite / labels.json live    |
| `CONFIDENCE_THRESHOLD`| `0.45`                   | Below this → status `uncertain`          |
| `PUBLIC_BASE_URL`     | `http://localhost:8000`  | Base used to build medicine `imageUrl`s  |

## Wiring to the backend

In `backend/.env`: `ML_PROVIDER=remote` and `ML_SERVICE_URL=http://localhost:8000`.
Then `POST /api/diagnosis` on the backend routes here and returns the same
advisory (medicine + picture included).

## Medicine pictures

`/medicine-image/{slug}.png` generates a labeled placeholder so the app always
has an image to show. For production, serve real product photos from this path
(static files / CDN) and point `PUBLIC_BASE_URL` at it.

> ⚠️ Treatment/medicine recommendations are general guidance for demonstration.
> Source real product/dosage data from a vetted agronomy authority and follow
> local regulations and label instructions.
