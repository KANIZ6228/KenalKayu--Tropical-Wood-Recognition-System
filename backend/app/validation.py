"""Privacy-preserving image upload validation."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.app.config import Settings


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}


@dataclass(frozen=True)
class ValidatedImage:
    image: Image.Image
    content: bytes


class ImageValidationError(ValueError):
    """An uploaded image cannot safely be used for inference."""


def validate_image(filename: str | None, content_type: str | None, content: bytes, settings: Settings) -> ValidatedImage:
    if not filename or filename.lower().rsplit(".", 1)[-1] not in {"jpg", "jpeg", "png"}:
        raise ImageValidationError("Unsupported file type. Upload a JPG, JPEG, or PNG image.")
    if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise ImageValidationError("Unsupported content type. Upload a JPG, JPEG, or PNG image.")
    if len(content) > settings.max_upload_bytes:
        raise ImageValidationError("Image is too large. Maximum upload size is 10 MB.")
    try:
        with Image.open(io.BytesIO(content)) as probe:
            probe.verify()
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as error:
        raise ImageValidationError("The uploaded image is corrupt or unreadable.") from error
    if image.width < settings.min_image_width or image.height < settings.min_image_height:
        raise ImageValidationError(
            f"Image is too small. Minimum size is {settings.min_image_width}x{settings.min_image_height} pixels."
        )
    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    if float(grayscale.std()) <= settings.uniform_std_threshold:
        raise ImageValidationError("Image is nearly uniform and does not contain enough visual information.")
    padded = np.pad(grayscale, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        - 4 * padded[1:-1, 1:-1]
    )
    if float(laplacian.var()) < settings.blur_threshold:
        raise ImageValidationError("Image is extremely blurry; please upload a sharper image.")
    return ValidatedImage(image=image, content=content)
