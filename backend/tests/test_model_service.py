import pytest

from backend.app.config import Settings
from backend.app.model_service import ModelService


def test_load_reports_missing_inference_configuration(tmp_path):
    service = ModelService(
        Settings(
            model_path=tmp_path / "model.keras",
            inference_config_path=tmp_path / "missing.json",
        )
    )

    with pytest.raises(RuntimeError, match="Inference configuration is missing"):
        service.load()


def test_load_reports_missing_model_artifact(tmp_path):
    config_path = tmp_path / "inference.json"
    config_path.write_text("{}", encoding="utf-8")
    service = ModelService(
        Settings(
            model_path=tmp_path / "missing.keras",
            inference_config_path=config_path,
        )
    )

    with pytest.raises(RuntimeError, match="Exported model is missing"):
        service.load()
