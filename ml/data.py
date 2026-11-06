"""TensorFlow data pipeline for sample-level KenalKayu splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml


def load_config(config_path: str | Path = "ml/config.yaml") -> dict[str, Any]:
    """Load the YAML training configuration."""
    path = Path(config_path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if "project_root" not in config:
        for ancestor in path.parents:
            if (ancestor / "data").is_dir() and (ancestor / "models").is_dir():
                config["project_root"] = str(ancestor)
                break
    config.setdefault("project_root", str(path.parent))
    return config


def _class_names(config: dict[str, Any]) -> list[str]:
    names = config.get("class_order")
    if not names or len(names) != len(set(names)):
        raise ValueError("config.yaml must define a unique, non-empty class_order.")
    return [str(name) for name in names]


def _image_root(config: dict[str, Any]) -> Path:
    paths = config.get("paths", {})
    source = str(config.get("data_source", "raw")).lower()
    configured = paths.get("processed_data" if source == "processed" else "raw_data")
    if configured is None:
        raise ValueError("config.yaml must define paths.raw_data or paths.processed_data.")
    return Path(config.get("project_root", ".")) / configured


def _label_index(value: object, class_names: list[str]) -> int:
    text = str(value).strip().lower()
    lowered = [name.lower() for name in class_names]
    if text in lowered:
        return lowered.index(text)
    if text.isdigit():
        number = int(text)
        if 1 <= number <= len(class_names):
            return number - 1
        if 0 <= number < len(class_names):
            return number
    for index, name in enumerate(lowered):
        if text == name[:2]:
            return index
    raise ValueError(f"Unknown species label {value!r}; expected one of {class_names}.")


def _preprocess_function(backbone: str):
    """Return the Keras preprocessing function matching ``backbone``."""
    key = backbone.lower().replace("-", "").replace("_", "")
    preprocessors = {
        "mobilenetv2": tf.keras.applications.mobilenet_v2.preprocess_input,
        "mobilenet": tf.keras.applications.mobilenet.preprocess_input,
        "efficientnetb0": tf.keras.applications.efficientnet.preprocess_input,
        "efficientnetb1": tf.keras.applications.efficientnet.preprocess_input,
        "efficientnetb2": tf.keras.applications.efficientnet.preprocess_input,
        "resnet50": tf.keras.applications.resnet50.preprocess_input,
        "resnet101": tf.keras.applications.resnet.preprocess_input,
        "xception": tf.keras.applications.xception.preprocess_input,
        "vgg16": tf.keras.applications.vgg16.preprocess_input,
    }
    try:
        return preprocessors[key]
    except KeyError as error:
        raise ValueError(f"Unsupported backbone preprocessing function: {backbone}") from error


def _augmentation_layer() -> tf.keras.Sequential:
    """Training augmentation pipeline for EfficientNetB0.
    
    Includes: horizontal/vertical flip, rotation (±15°), translation (±10%),
    brightness/contrast (±15%), zoom (±15%).
    Applied only to training split; val/test use no augmentation.
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomFlip("vertical"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
            tf.keras.layers.RandomContrast(0.15),
            tf.keras.layers.RandomZoom(height_factor=(-0.15, 0.15), width_factor=(-0.15, 0.15)),
        ],
        name="training_augmentation",
    )


def _load_image(path: tf.Tensor, image_size: tuple[int, int], preprocess: Any) -> tf.Tensor:
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, image_size, antialias=True)
    return preprocess(tf.cast(image, tf.float32))


class DataPipeline:
    """Build datasets from a split manifest and expose class statistics."""

    def __init__(
        self,
        splits_path: str | Path = "data/metadata/splits.csv",
        config_path: str | Path = "ml/config.yaml",
    ) -> None:
        self.config = load_config(config_path)
        self.class_names = _class_names(self.config)
        self.image_size = tuple(int(value) for value in self.config.get("image_size", [224, 224]))
        if len(self.image_size) != 2:
            raise ValueError("image_size must contain [height, width].")
        self.batch_size = int(self.config.get("batch_size", 32))
        self._preprocess = _preprocess_function(str(self.config.get("backbone", "")))
        self.splits = pd.read_csv(splits_path)
        required = {"image_filename", "species_code", "split"}
        missing = required - set(self.splits.columns)
        if missing:
            raise ValueError(f"splits.csv is missing columns: {sorted(missing)}")
        self._indices = self.splits["species_code"].map(
            lambda value: _label_index(value, self.class_names)
        ).astype("int32")
        self.class_counts = {
            name: int((self._indices == index).sum())
            for index, name in enumerate(self.class_names)
        }
        self.class_weights = self._compute_class_weights()

    def _compute_class_weights(self) -> dict[int, float]:
        total = len(self._indices)
        present = [count for count in self.class_counts.values() if count > 0]
        if total == 0 or not present:
            return {}
        class_count = len(present)
        return {
            index: total / (class_count * count)
            for index, count in enumerate(self.class_counts.values())
            if count > 0
        }

    def _rows_for_split(self, split: str) -> pd.DataFrame:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test.")
        rows = self.splits[self.splits["split"] == split].copy()
        rows["_label"] = rows["species_code"].map(
            lambda value: _label_index(value, self.class_names)
        )
        return rows

    def build_dataset(
        self,
        split: str,
        shuffle: bool | None = None,
        augment: bool = False,
    ) -> tf.data.Dataset:
        """Return a batched, prefetched dataset for one manifest split."""
        if split != "train" and (augment or shuffle):
            raise ValueError("Validation and test datasets cannot be augmented or shuffled.")
        rows = self._rows_for_split(split)
        paths = [str(self._image_root / filename) for filename in rows["image_filename"]]
        labels = rows["_label"].to_numpy(dtype=np.int32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        if shuffle:
            dataset = dataset.shuffle(
                max(len(paths), 1),
                seed=int(self.config.get("seed", 42)),
                reshuffle_each_iteration=False,
            )
        dataset = dataset.map(
            lambda path, label: (_load_image(path, self.image_size, self._preprocess), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        if augment:
            augmentation = _augmentation_layer()
            dataset = dataset.map(
                lambda image, label: (augmentation(image, training=True), label),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        return dataset.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)

    @property
    def _image_root(self) -> Path:
        return _image_root(self.config)

    def save_augmented_examples(
        self,
        output_path: str | Path = "reports/figures/augmented_examples.png",
        count: int = 9,
    ) -> None:
        """Save a grid of training examples after augmentation."""
        dataset = self.build_dataset("train", shuffle=True, augment=True)
        batch_images, batch_labels = next(iter(dataset))
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure, axes = plt.subplots(3, 3, figsize=(9, 9))
        for axis, image, label in zip(axes.flat, batch_images[:count], batch_labels[:count]):
            values = image.numpy()
            values = (values - values.min()) / max(values.max() - values.min(), 1e-6)
            axis.imshow(values)
            axis.set_title(self.class_names[int(label)])
            axis.axis("off")
        for axis in axes.flat[count:]:
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(output, dpi=160)
        plt.close(figure)


def build_dataset(
    split: str,
    shuffle: bool | None = None,
    augment: bool = False,
    splits_path: str | Path = "data/metadata/splits.csv",
    config_path: str | Path = "ml/config.yaml",
) -> tf.data.Dataset:
    """Convenience wrapper for constructing one dataset."""
    return DataPipeline(splits_path, config_path).build_dataset(split, shuffle, augment)


def save_class_metadata(
    pipeline: DataPipeline,
    output_path: str | Path = "reports/class_metadata.json",
) -> None:
    """Persist class names, counts, and weights for experiment records."""
    Path(output_path).write_text(
        json.dumps(
            {
                "class_names": pipeline.class_names,
                "class_counts": pipeline.class_counts,
                "class_weights": pipeline.class_weights,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
