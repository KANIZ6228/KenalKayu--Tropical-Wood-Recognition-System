# KenalKayu testing checklist

Use this checklist with the backend and frontend running. Record the observed
result, any issue, and the test date. Do not upload sensitive images.

| Test case | Result | Issues | Date |
|---|---|---|---|
| Valid image of durian |  |  |  |
| Valid image of gerutu |  |  |  |
| Valid image of jelutong |  |  |  |
| Valid image of keranji |  |  |  |
| Valid image of keruing |  |  |  |
| Valid image of machang |  |  |  |
| Valid image of medang |  |  |  |
| Valid image of perupok |  |  |  |
| Valid image of sesendok |  |  |  |
| Valid image of sinpoh |  |  |  |
| Image of a non-wood object |  |  |  |
| Very blurry image |  |  |  |
| Very small image |  |  |  |
| Wrong file type |  |  |  |
| Oversized file (>10 MB) |  |  |  |
| Low-confidence wood image |  |  |  |

## Automated checks

From the repository root:

```powershell
python -m pytest backend/tests ml/tests
```

The real-model end-to-end smoke test is
`backend/tests/test_e2e.py`. It is skipped when
`models/kenalkayu_model.keras`, `models/inference_config.json`, or three images
under `backend/tests/fixtures/sample_images/` are unavailable.

Frontend checks run from `frontend/`:

```powershell
npm run lint
npm run test
npm run build
```

## CORS and environment variables

Copy `.env.example` to `.env` and set `KENALKAYU_CORS_ORIGINS` to a
comma-separated list of browser origins. The default permits the Vite
development origin:

```text
KENALKAYU_CORS_ORIGINS=http://localhost:5173
```

Relevant backend variables are documented in
[`.env.example`](../.env.example):

- `KENALKAYU_MODEL_PATH` and `KENALKAYU_INFERENCE_CONFIG` select model artifacts.
- `KENALKAYU_SPECIES_INFO` selects the validated species catalog.
- `KENALKAYU_CORS_ORIGINS` configures allowed React origins.
- `KENALKAYU_SAVE_UPLOADS=true` enables explicit debug upload saving; it is
  false by default for privacy.
- `KENALKAYU_MAX_UPLOAD_MB`, minimum dimensions, blur, and uniformity thresholds
  control upload validation.

The frontend reads `VITE_API_URL` at build/dev time. For example:

```text
VITE_API_URL=http://localhost:8000
```

When the API is served from another origin, include that origin in
`KENALKAYU_CORS_ORIGINS` and restart the backend.

## Port 8000 already in use

Windows error 10048 means that port 8000 is already occupied. TensorFlow
oneDNN, CPU, or GPU messages are informational and are unrelated to this
socket-binding error.

The development script [`scripts/run_dev.ps1`](../scripts/run_dev.ps1) starts
both Uvicorn and Vite. Do not run a separate Uvicorn command at the same time.
To identify the listener safely:

```powershell
.\scripts\check_port.ps1
```

If it returns a healthy KenalKayu response, use the existing backend. If the
reported process is one you recognize and no longer need, stop its specific
PID:

```powershell
Stop-Process -Id <PID>
```

Do not stop an unfamiliar process. As an alternative, keep port 8000 and use
port 8001 for a second backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app `
  --host 127.0.0.1 --port 8001
```

For that alternative, set `VITE_API_URL=http://localhost:8001` in
`frontend/.env` and restart the frontend. The backend CORS setting still needs
to allow the frontend origin, usually
`KENALKAYU_CORS_ORIGINS=http://localhost:5173`.
