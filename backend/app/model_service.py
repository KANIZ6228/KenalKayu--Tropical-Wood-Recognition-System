"""Model loading and inference service."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image

from backend.app.config import Settings

logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: tf.keras.Model | Any | None = None
        self.class_names: list[str] = []
        self.image_size: tuple[int, int] = (224, 224)
        self.threshold = 0.6
        self.preprocess_name = ""
        self.model_version = "unloaded"

    def load(self) -> None:
        if not self.settings.inference_config_path.exists():
            raise RuntimeError(
                f"Inference configuration is missing: {self.settings.inference_config_path}. "
                "Run ml.choose_threshold.py or ml.export_model.py after training a real model."
            )
        if not self.settings.model_path.exists():
            raise RuntimeError(
                f"Exported model is missing: {self.settings.model_path}. "
                "Run ml.export_model.py with a completed experiment directory."
            )
        try:
            config = json.loads(self.settings.inference_config_path.read_text(encoding="utf-8"))
            self.class_names = [str(value) for value in config["class_names"]]
            self.image_size = tuple(int(value) for value in config["image_size"])
            self.threshold = float(config["confidence_threshold"])
            self.preprocess_name = str(config["preprocess"])
            self.model = tf.keras.models.load_model(self.settings.model_path, compile=False)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not load inference model/config: {error}") from error
        if len(self.image_size) != 2 or any(value <= 0 for value in self.image_size):
            raise RuntimeError("Inference configuration image_size must contain two positive integers.")
        if not 0 <= self.threshold <= 1:
            raise RuntimeError("Inference configuration confidence_threshold must be between 0 and 1.")
        output_shape = self.model.output_shape
        output_count = output_shape[-1] if isinstance(output_shape, tuple) else None
        if output_count != len(self.class_names):
            raise RuntimeError(
                "Model output dimension does not match inference class_names: "
                f"model={output_count}, classes={len(self.class_names)}."
            )
        self.model_version = self.settings.model_path.stem
        logger.info("Loaded model version=%s classes=%d", self.model_version, len(self.class_names))

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        tensor = tf.image.resize(np.asarray(image), self.image_size, antialias=True)
        tensor = tf.cast(tensor, tf.float32)
        name = self.preprocess_name.lower().replace("-", "").replace("_", "")
        if "mobilenetv2" in name:
            tensor = tf.keras.applications.mobilenet_v2.preprocess_input(tensor)
        elif "efficientnet" in name:
            tensor = tf.keras.applications.efficientnet.preprocess_input(tensor)
        elif "resnet" in name:
            tensor = tf.keras.applications.resnet.preprocess_input(tensor)
        elif "xception" in name:
            tensor = tf.keras.applications.xception.preprocess_input(tensor)
        else:
            raise ValueError(f"Unsupported preprocessing function: {self.preprocess_name}")
        return tensor.numpy()[None, ...]

    def predict(self, image: Image.Image) -> list[tuple[str, float]]:
        if self.model is None:
            raise RuntimeError("Model service is not loaded.")
        probabilities = np.asarray(self.model.predict(self._preprocess(image), verbose=0))[0]
        if probabilities.shape != (len(self.class_names),):
            raise RuntimeError(
                "Model prediction shape does not match inference class_names: "
                f"prediction={probabilities.shape}, classes={len(self.class_names)}."
            )
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.isclose(probabilities.sum(), 1.0, atol=1e-4)
        ):
            raise RuntimeError("Model returned invalid class probabilities; expected a finite softmax distribution.")
        indices = np.argsort(probabilities)[::-1][:3]
        return [(self.class_names[int(index)], float(probabilities[index])) for index in indices]
