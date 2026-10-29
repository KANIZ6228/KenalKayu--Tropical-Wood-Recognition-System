"""API request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Prediction(BaseModel):
    species: str
    confidence: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    status: Literal["ok", "uncertain", "unsupported", "out_of_domain"]
    message: str
    top_prediction: Prediction | None
    top3: list[Prediction]
    species_info: dict[str, Any] | None
    model_version: str
    confidence_threshold: float
    accepted: bool | None
    disclaimer: str = "Research prototype for 10 species only."


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_loaded: bool
