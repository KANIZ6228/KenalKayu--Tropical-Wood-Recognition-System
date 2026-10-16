# KenalKayu

KenalKayu is a research prototype that recognises images of 10 tropical wood
species from CAIRO samples. It is not a general wood identifier and should not
be used to identify species outside the collected data.

## Project layout

- `ml/` - training, evaluation, and model export
- `backend/` - FastAPI service
- `frontend/` - web client
- `data/` - local raw, processed, and metadata files (not committed)
- `models/` - locally generated model files (not committed)
- `reports/`, `docs/`, `experiments/` - project outputs and documentation

## Setup

Python 3.10 or newer is recommended. Use a virtual environment for each
development machine.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-backend.txt
```

### macOS/Linux

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-backend.txt
```

Place local datasets under `data/raw/` and metadata under `data/metadata/`.
Do not commit datasets, images, model weights, or other generated artifacts.
Configure and run experiments using [`ml/config.yaml`](ml/config.yaml).

## Run the backend

Copy `.env.example` to `.env`, place the exported model and inference
configuration in `models/`, then start FastAPI:

```powershell
python -m uvicorn backend.app.main:app --reload
```

The API docs are available at `http://localhost:8000/docs`.

Port 8000 is the default. If Uvicorn reports Windows error 10048, another
process is already using that port. Inspect it without stopping anything:

```powershell
.\scripts\check_port.ps1
```

If the health response reports `model_loaded: true`, the backend is already
running; do not start a second Uvicorn process. Otherwise, inspect the
reported PID and stop it only if you recognize it:

```powershell
Stop-Process -Id <PID>
```

To use port 8001 instead, start the backend with
`--port 8001`, set `VITE_API_URL=http://localhost:8001` in
`frontend/.env`, and include the frontend origin (normally
`http://localhost:5173`) in `KENALKAYU_CORS_ORIGINS`. Restart both services
after changing these settings.
