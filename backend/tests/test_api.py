import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.main import create_app


class FakeModel:
    model = object()
    model_version = "test-model"
    threshold = 0.75

    def predict(self, image):
        return [("durian", 0.9), ("gerutu", 0.06), ("jelutong", 0.04)]


class LowConfidenceModel(FakeModel):
    threshold = 0.95

    def predict(self, image):
        return [("durian", 0.5), ("gerutu", 0.3), ("jelutong", 0.2)]


def client(tmp_path, service=None):
    settings = Settings(
        species_info_path="backend/data/species_info.json",
        min_image_width=16,
        min_image_height=16,
        blur_threshold=0,
        uniform_std_threshold=0,
    )
    return TestClient(create_app(settings, service or FakeModel()))


def image_bytes():
    image = Image.fromarray(np.random.default_rng(2).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_health_and_valid_image(tmp_path):
    with client(tmp_path) as test_client:
        root = test_client.get("/")
        assert root.status_code == 200
        assert root.json()["health"] == "/health"
        assert test_client.get("/health").json() == {"status": "ok", "model_loaded": True}
        response = test_client.post("/predict", files={"file": ("sample.png", image_bytes(), "image/png")})
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "ok"
        assert result["accepted"] is True
        assert result["top_prediction"]["species"] == "durian"
        assert result["confidence_threshold"] == 0.75


def test_rejects_corrupt_wrong_type_and_oversized(tmp_path):
    with client(tmp_path) as test_client:
        assert test_client.post("/predict", files={"file": ("sample.png", b"bad", "image/png")}).json()["status"] == "unsupported"
        assert test_client.post("/predict", files={"file": ("sample.txt", b"bad", "text/plain")}).json()["status"] == "unsupported"
        settings = Settings(species_info_path="backend/data/species_info.json", max_upload_bytes=2)
        oversized = TestClient(create_app(settings, FakeModel()))
        with oversized:
            assert oversized.post("/predict", files={"file": ("sample.png", image_bytes(), "image/png")}).json()["status"] == "unsupported"


def test_low_confidence_is_uncertain_without_species_info(tmp_path):
    with client(tmp_path, LowConfidenceModel()) as test_client:
        result = test_client.post("/predict", files={"file": ("sample.png", image_bytes(), "image/png")}).json()
        assert result["status"] == "uncertain"
        assert result["accepted"] is False
        assert result["top_prediction"]["species"] == "durian"
        assert result["species_info"]["display_name"]
        assert result["confidence_threshold"] == 0.95
        assert len(result["top3"]) == 3
