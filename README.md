# KenalKayu

## Tropical Wood Recognition System

> A full-stack computer-vision research prototype that recognises tropical wood
> species from images of the collected CAIRO samples.

[![Frontend](https://img.shields.io/badge/frontend-React%20%2B%20Vite-61DAFB?logo=react&logoColor=20232a)](frontend/)
[![Backend](https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white)](backend/)
[![ML](https://img.shields.io/badge/ML-TensorFlow%20%7C%20EfficientNetB0-FF6F00?logo=tensorflow&logoColor=white)](ml/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements-backend.txt)

KenalKayu combines a responsive React interface, a typed FastAPI service, and a
TensorFlow image-classification model into a practical end-to-end ML product.
Users upload a wood image, receive a confidence-aware prediction, and can
explore reference information and approved sources for the predicted species.

> **Important scope:** KenalKayu is a research prototype, not a general-purpose
> wood identifier. It recognises only the 10 species represented in the
> collected dataset and should not be used as an authoritative identification
> service outside that domain.

## Why this project stands out

- **End-to-end ML product:** data preparation, reproducible training, model
  export, API inference, and a polished browser experience live in one repo.
- **Responsible predictions:** unsupported, blurry, undersized, oversized, and
  low-confidence uploads are handled explicitly instead of being presented as
  reliable classifications.
- **Explainable result experience:** the UI shows the top prediction, confidence
  bar, top-three alternatives, species context, botanical name, description,
  and source attribution.
- **Production-minded API design:** FastAPI validation, health checks, CORS
  configuration, OpenAPI documentation, model lifecycle loading, and structured
  response schemas.
- **Reproducible experimentation:** fixed class order, documented
  MobileNetV2 preprocessing, dataset split metadata, experiment logs, and
  model-card documentation.
- **Privacy-conscious defaults:** upload debugging is disabled by default and
  uploaded files are not saved unless explicitly enabled.

## Features

### User experience

- Drag-and-drop or browse-to-upload image selection.
- JPG and PNG validation with a 10 MB default upload limit.
- Local image preview before inference.
- Clear loading, retry, error, unsupported, uncertain, and **out-of-domain** states.
- Responsive interface with keyboard-accessible upload controls.
- Supported-species modal for browsing the recognition catalog.
- Confidence-aware top result and top-three predictions.
- Species information with botanical name, description, and approved sources.
- **Wood-themed UI** with timber textures, growth-ring watermark, and wood-block logo.

### Backend and ML

- `GET /health` reports whether the model is loaded.
- `GET /species` returns the validated species catalog.
- `POST /predict` accepts an image and returns a structured prediction.
- Image checks for file type, dimensions, file size, blur, and near-uniform images.
- Configurable confidence threshold; the current inference contract uses `0.60`.
- **Out-of-domain detection** rejects non-wood images (apples, cats, random objects) using entropy and max-probability thresholds.
- **EfficientNetB0 backbone** with 224 x 224 input preprocessing.
- Training, evaluation, split generation, audit, threshold selection, and model export scripts under [`ml/`](ml/).
- Interactive API documentation at `/docs`.

## Recognised species

`durian` Â· `gerutu` Â· `jelutong` Â· `keranji` Â· `keruing` Â· `machang` Â·
`medang` Â· `perupok` Â· `sesendok` Â· `sinpoh`

The model contract for the class order is documented in
[`ml/config.yaml`](ml/config.yaml), and intended use and limitations are
documented in [`models/MODEL_CARD.md`](models/MODEL_CARD.md).

## Tech stack

| Layer | Technologies |
| --- | --- |
| Frontend | React 18, Vite, JavaScript, CSS, Vitest, Testing Library, ESLint |
| Backend | Python 3.10+, FastAPI, Uvicorn, Pydantic, python-multipart |
| Machine learning | TensorFlow, Keras, **EfficientNetB0**, NumPy, Pillow |
| Data and experiments | pandas, scikit-learn, PyYAML, Matplotlib, Seaborn |
| Quality and delivery | pytest, Vitest, ESLint, OpenAPI, model card, experiment logs |

## Architecture

```text
Browser
  |
  | React + Vite (http://localhost:5173)
  |  - upload and preview
  |  - validation and result presentation
  |
  +---- POST /predict ----> FastAPI (http://localhost:8000)
  |                          - validates image
  |                          - loads TensorFlow model
  |                          - returns prediction and species metadata
  |
  +---- GET /species -----> species catalog
  +---- GET /health ------> service/model status
```

## Quick start

### Prerequisites

- Python 3.10 or newer
- Node.js and npm
- A local model at `models/kenalkayu_model.keras`
- Its matching inference configuration at
  `models/inference_config.json`

The repository already contains the model artifacts in the development setup.
If you are setting up a fresh clone, obtain or generate the model artifacts
before starting the backend.

### 1. Install Python dependencies

#### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-backend.txt
```

If PowerShell blocks activation, run this once for the current user or use the
virtual-environment interpreter directly:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

#### macOS/Linux

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-backend.txt
```

### 2. Install frontend dependencies

```powershell
cd frontend
npm install
cd ..
```

### 3. Configure local environment

The default values work for the standard local ports. To make the configuration
explicit, copy the examples:

```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```

The backend permits `http://localhost:5173` and
`http://127.0.0.1:5173` by default. The frontend uses
`http://127.0.0.1:8000` by default through `VITE_API_URL`.

## Run both frontend and backend

### Option A: one command on Windows (recommended)

From the repository root, with the virtual environment available:

```powershell
.\scripts\run_dev.ps1
```

This starts:

- Frontend: <http://127.0.0.1:5173>
- Backend: <http://127.0.0.1:8000>
- API docs: <http://127.0.0.1:8000/docs>

Keep this PowerShell window open while developing. Press `Ctrl+C` when finished,
then stop the two PIDs printed by the script if either process remains.

On macOS/Linux, use:

```bash
./scripts/run_dev.sh
```

### Option B: two terminals (clearest for debugging)

**Terminal 1 - backend**

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 - frontend**

```powershell
cd frontend
npm run dev -- --host 127.0.0.1
```

Open <http://127.0.0.1:5173> in a browser. Confirm the backend first at
<http://127.0.0.1:8000/health>; a healthy response should include
`"model_loaded": true`.

### Running on a different backend port

If port 8000 is already in use, use a second backend port and point Vite to it:

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8001
```

Create or update `frontend/.env`:

```text
VITE_API_URL=http://localhost:8001
```

Ensure the frontend origin is present in `KENALKAYU_CORS_ORIGINS`, then restart
both services. To inspect port 8000 without stopping processes:

```powershell
.\scripts\check_port.ps1
```

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service links and status |
| `GET` | `/health` | Model-loaded health check |
| `GET` | `/species` | Supported species and reference metadata |
| `POST` | `/predict` | Multipart image prediction using the `file` field |

### Prediction response statuses

| Status | Meaning |
| --- | --- |
| `ok` | High-confidence prediction (≥ 0.60) for a known species |
| `uncertain` | Best match below confidence threshold |
| `unsupported` | Image failed validation (type, size, blur, etc.) |
| `out_of_domain` | Image does not match any of the 10 wood species (e.g., apples, cats, random objects) |

For an interactive request builder and response schema, open
<http://127.0.0.1:8000/docs> after starting the backend.

## Development and testing

Backend and ML tests from the repository root:

```powershell
python -m pytest backend/tests ml/tests
```

Frontend checks from `frontend/`:

```powershell
npm run lint
npm run test
npm run build
```

The broader manual testing checklist is in
[`docs/TESTING.md`](docs/TESTING.md). The real-model end-to-end test is skipped
when required model or fixture files are unavailable.

## Project structure

```text
backend/       FastAPI application, validation, schemas, model service, catalog
frontend/      React/Vite application and UI tests
ml/            Training, evaluation, auditing, export, and split utilities
models/        Model card and inference contract/artifacts
data/          Dataset, metadata, and processed-data locations
experiments/   Experiment logs and run outputs
reports/       Evaluation and dataset-audit reports
docs/          Testing and operational documentation
scripts/       Cross-platform development launch and port helpers
```

## Configuration

Backend settings are read from environment variables. The complete template is
in [`.env.example`](.env.example).

| Variable | Default | Purpose |
| --- | --- | --- |
| `KENALKAYU_MODEL_PATH` | `models/kenalkayu_model.keras` | Model artifact path |
| `KENALKAYU_INFERENCE_CONFIG` | `models/inference_config.json` | Inference contract |
| `KENALKAYU_SPECIES_INFO` | `backend/data/species_info.json` | Species catalog |
| `KENALKAYU_CORS_ORIGINS` | Local Vite origins | Allowed browser origins |
| `KENALKAYU_MAX_UPLOAD_MB` | `10` | Maximum upload size |
| `KENALKAYU_SAVE_UPLOADS` | `false` | Explicitly enable debug upload saving |
| `KENALKAYU_MIN_IMAGE_WIDTH` | `64` | Minimum image width |
| `KENALKAYU_MIN_IMAGE_HEIGHT` | `64` | Minimum image height |
| `KENALKAYU_BLUR_THRESHOLD` | `10` | Blur detection threshold |
| `KENALKAYU_UNIFORM_STD_THRESHOLD` | `3` | Near-uniform image threshold |
| `KENALKAYU_ENTROPY_THRESHOLD` | `2.3` | OOD detection: entropy threshold (higher = more conservative) |
| `KENALKAYU_MAX_SOFTMAX_THRESHOLD` | `0.12` | OOD detection: max probability threshold (lower = more conservative) |

The frontend setting is documented in
[`frontend/.env.example`](frontend/.env.example):

```text
VITE_API_URL=http://127.0.0.1:8000
```

## Responsible-use notes

- Predictions are limited to the 10 supported classes.
- Different cameras, lighting, preparation methods, and wood materials may
  reduce performance.
- Confidence thresholding helps identify uncertain inputs; it does not make the
  system reliable outside the collected domain.
- Do not commit private datasets, uploaded images, generated reports, or model
  artifacts without checking their intended distribution.

## Documentation

- [Model card](models/MODEL_CARD.md)
- [Testing checklist](docs/TESTING.md)
- [Training configuration](ml/config.yaml)
- [Backend application](backend/app/main.py)
- [Frontend application](frontend/src/App.jsx)
