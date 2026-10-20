"""Environment-backed backend configuration."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _project_path(environment_name: str, default: str) -> Path:
    configured = Path(os.getenv(environment_name, default))
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


class Settings(BaseModel):
    model_path: Path = _project_path("KENALKAYU_MODEL_PATH", "models/kenalkayu_model.keras")
    inference_config_path: Path = _project_path(
        "KENALKAYU_INFERENCE_CONFIG", "models/inference_config.json"
    )
    species_info_path: Path = _project_path(
        "KENALKAYU_SPECIES_INFO", "backend/data/species_info.json"
    )
    max_upload_bytes: int = Field(
        default=int(os.getenv("KENALKAYU_MAX_UPLOAD_MB", "10")) * 1024 * 1024,
        gt=0,
    )
    min_image_width: int = Field(default=int(os.getenv("KENALKAYU_MIN_IMAGE_WIDTH", "64")), gt=0)
    min_image_height: int = Field(default=int(os.getenv("KENALKAYU_MIN_IMAGE_HEIGHT", "64")), gt=0)
    blur_threshold: float = float(os.getenv("KENALKAYU_BLUR_THRESHOLD", "20"))
    uniform_std_threshold: float = float(os.getenv("KENALKAYU_UNIFORM_STD_THRESHOLD", "3"))
    save_uploads: bool = os.getenv("KENALKAYU_SAVE_UPLOADS", "false").lower() == "true"
    upload_debug_dir: Path = _project_path(
        "KENALKAYU_UPLOAD_DEBUG_DIR", "reports/upload_debug"
    )
    cors_origins: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "KENALKAYU_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]
