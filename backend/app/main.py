"""FastAPI application for KenalKayu inference."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import Settings
from backend.app.model_service import ModelService
from backend.app.schemas import HealthResponse, PredictResponse, Prediction
from backend.app.species import load_species
from backend.app.validation import ImageValidationError, validate_image

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, model_service: ModelService | None = None) -> FastAPI:
    app_settings = settings or Settings()
    service = model_service or ModelService(app_settings)
    catalog = load_species(app_settings.species_info_path)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if model_service is None:
            service.load()
        application.state.model_service = service
        application.state.settings = app_settings
        application.state.species = catalog
        yield

    application = FastAPI(title="KenalKayu API", version="1.0.0", lifespan=lifespan)
    application.state.model_service = service
    application.state.settings = app_settings
    application.state.species = catalog
    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/")
    async def root() -> dict[str, str]:
        return {
            "service": "KenalKayu API",
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
            "predict": "/predict",
        }

    @application.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        return HealthResponse(model_loaded=request.app.state.model_service.model is not None)

    @application.get("/species")
    async def species(request: Request) -> list[dict]:
        return [
            {"species": name, **info.model_dump(mode="json")}
            for name, info in request.app.state.species.items()
        ]

    @application.post("/predict", response_model=PredictResponse)
    async def predict(request: Request, file: UploadFile = File(...)) -> PredictResponse:
        settings: Settings = request.app.state.settings
        content = await file.read(settings.max_upload_bytes + 1)
        try:
            validated = validate_image(file.filename, file.content_type, content, settings)
        except ImageValidationError as error:
            return PredictResponse(
                status="unsupported", message=str(error), top_prediction=None, top3=[],
                species_info=None, model_version=request.app.state.model_service.model_version,
                confidence_threshold=request.app.state.model_service.threshold, accepted=None,
            )
        if settings.save_uploads:
            settings.upload_debug_dir.mkdir(parents=True, exist_ok=True)
            safe_name = Path(file.filename or "upload").name
            target = settings.upload_debug_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_{safe_name}"
            target.write_bytes(validated.content)
        
        # Use OOD detection
        predictions, is_ood, entropy, max_prob = request.app.state.model_service.predict_with_ood_check(validated.image)
        top3 = [Prediction(species=species, confidence=confidence) for species, confidence in predictions]
        top = top3[0]
        
        # Out-of-domain: image is not from the 10 wood species
        if is_ood:
            return PredictResponse(
                status="out_of_domain",
                message=(
                    "This image does not appear to match any of the 10 wood species in our dataset. "
                    "The model is trained only on: durian, gerutu, jelutong, keranji, keruing, "
                    "machang, medang, perupok, sesendok, and sinpoh. Please provide a wood sample "
                    "from one of these species."
                ),
                top_prediction=top, top3=top3,
                species_info=None,
                model_version=request.app.state.model_service.model_version,
                confidence_threshold=request.app.state.model_service.threshold, accepted=False,
            )
        
        if top.confidence < request.app.state.model_service.threshold:
            return PredictResponse(
                status="uncertain",
                message=(
                    "Low confidence — this is the model's best match, "
                    "but the species is not confirmed."
                ),
                top_prediction=top, top3=top3,
                species_info=request.app.state.species[top.species].model_dump(mode="json"),
                model_version=request.app.state.model_service.model_version,
                confidence_threshold=request.app.state.model_service.threshold, accepted=False,
            )
        return PredictResponse(
            status="ok", message="Prediction completed.", top_prediction=top, top3=top3,
            species_info=request.app.state.species[top.species].model_dump(mode="json"),
            model_version=request.app.state.model_service.model_version,
            confidence_threshold=request.app.state.model_service.threshold, accepted=True,
        )

    return application


app = create_app()
