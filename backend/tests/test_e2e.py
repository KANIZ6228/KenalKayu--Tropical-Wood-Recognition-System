"""Optional smoke test against the real exported model and local sample images."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "kenalkayu_model.keras"
INFERENCE_CONFIG_PATH = ROOT / "models" / "inference_config.json"
SAMPLE_DIR = Path(__file__).resolve().parent / "fixtures" / "sample_images"
SAMPLE_IMAGES = sorted(
    path for path in SAMPLE_DIR.glob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists()
    or not INFERENCE_CONFIG_PATH.exists()
    or len(SAMPLE_IMAGES) < 3,
    reason="Real exported model, inference config, or three local sample images are missing",
)


def test_real_model_accepts_three_sample_images():
    with TestClient(app) as client:
        for image_path in SAMPLE_IMAGES[:3]:
            with image_path.open("rb") as image:
                media_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
                response = client.post(
                    "/predict",
                    files={"file": (image_path.name, image, media_type)},
                )
            assert response.status_code == 200
            payload = response.json()
            assert payload["status"] in {"ok", "uncertain", "unsupported"}
            assert isinstance(payload["message"], str)
            assert isinstance(payload["top3"], list)
            assert "model_version" in payload
            assert payload["disclaimer"] == "Research prototype for 10 species only."
