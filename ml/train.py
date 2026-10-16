"""Train a reproducible two-stage transfer-learning classifier."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from ml.data import DataPipeline, load_config


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow random generators."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _backbone_class(name: str) -> type[tf.keras.Model]:
    candidates = {
        "mobilenetv2": tf.keras.applications.MobileNetV2,
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "efficientnetb1": tf.keras.applications.EfficientNetB1,
        "resnet50": tf.keras.applications.ResNet50,
        "xception": tf.keras.applications.Xception,
    }
    key = name.lower().replace("-", "").replace("_", "")
    try:
        return candidates[key]
    except KeyError as error:
        raise ValueError(f"Unsupported backbone: {name}") from error


def build_model(
    config: dict[str, Any],
    class_count: int | None = None,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a classifier and its frozen feature extractor."""
    backbone_name = str(config.get("backbone", "MobileNetV2"))
    backbone_type = _backbone_class(backbone_name)
    image_size = tuple(int(value) for value in config.get("image_size", [224, 224]))
    classes = class_count or len(config.get("class_order", []))
    if classes <= 0:
        raise ValueError("config.yaml must define class_order.")
    backbone = backbone_type(
        include_top=False,
        weights=weights,
        input_shape=(*image_size, 3),
    )
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*image_size, 3), name="image")
    features = backbone(inputs, training=False)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(features)
    dropped = tf.keras.layers.Dropout(float(config.get("dropout", 0.3)))(pooled)
    outputs = tf.keras.layers.Dense(classes, activation="softmax", name="class_output")(dropped)
    return tf.keras.Model(inputs, outputs, name="kenalkayu_classifier"), backbone


def _freeze_top_layers(backbone: tf.keras.Model, layer_count: int) -> None:
    """Unfreeze only the requested top layers, always keeping BatchNorm frozen."""
    backbone.trainable = True
    cutoff = max(0, len(backbone.layers) - max(0, layer_count))
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= cutoff and not isinstance(layer, tf.keras.layers.BatchNormalization)


def _compile(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def _callbacks(run_dir: Path, stage: str) -> list[tf.keras.callbacks.Callback]:
    checkpoint = run_dir / f"best_{stage}.weights.h5"
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.25, patience=2, min_lr=1e-8, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint, monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=1
        ),
        tf.keras.callbacks.TensorBoard(run_dir / "tensorboard" / stage),
    ]


def _merge_history(
    first: tf.keras.callbacks.History, second: tf.keras.callbacks.History
) -> dict[str, list[float]]:
    keys = sorted(set(first.history) | set(second.history))
    return {
        key: list(first.history.get(key, [])) + list(second.history.get(key, []))
        for key in keys
    }


def _save_curves(history: dict[str, list[float]], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.get("loss", []), label="train")
    axes[0].plot(history.get("val_loss", []), label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(history.get("accuracy", []), label="train")
    axes[1].plot(history.get("val_accuracy", []), label="validation")
    axes[1].set_title("Accuracy")
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _append_experiment_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train(
    config_path: str | Path = "ml/config.yaml",
    run_name: str = "baseline",
    splits_path: str | Path = "data/metadata/splits.csv",
    weights: str | None = "imagenet",
) -> Path:
    """Train both stages and return the experiment directory."""
    config_path = Path(config_path)
    config = load_config(config_path)
    set_seeds(int(config.get("seed", 42)))
    pipeline = DataPipeline(splits_path, config_path)
    root = Path(config.get("paths", {}).get("experiments", "experiments"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}_{run_name}"
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "config.yaml")
    (run_dir / "class_names.json").write_text(
        json.dumps(pipeline.class_names, indent=2) + "\n", encoding="utf-8"
    )
    print(f"TensorFlow version: {tf.__version__}")

    train_dataset = pipeline.build_dataset("train", shuffle=True, augment=True)
    validation_dataset = pipeline.build_dataset("val", shuffle=False, augment=False)
    model, backbone = build_model(config, len(pipeline.class_names), weights)
    learning_rates = config.get("learning_rates", {})
    epochs = config.get("epochs", {})
    _compile(model, float(learning_rates.get("classifier", 1e-3)))
    first = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=int(epochs.get("frozen_backbone", 20)),
        class_weight=pipeline.class_weights,
        callbacks=_callbacks(run_dir, "head"),
        verbose=1,
    )

    _freeze_top_layers(backbone, int(config.get("fine_tune_layers", 20)))
    fine_tuning_epochs = int(epochs.get("fine_tuning", 10))
    _compile(model, float(learning_rates.get("fine_tuning", 1e-5)))
    second = (
        model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=fine_tuning_epochs,
            class_weight=pipeline.class_weights,
            callbacks=_callbacks(run_dir, "fine_tuning"),
            verbose=1,
        )
        if fine_tuning_epochs > 0
        else tf.keras.callbacks.History()
    )
    history = _merge_history(first, second)
    pd_frame = pd.DataFrame(history)
    pd_frame.to_csv(run_dir / "history.csv", index_label="epoch")
    _save_curves(history, run_dir / "training_curves.png")
    model.save(run_dir / "model.keras")
    best_loss = min(history.get("val_loss", [float("nan")]))
    best_accuracy = max(history.get("val_accuracy", [float("nan")]))
    log_row = {
        "run_id": run_id,
        "date": datetime.now(timezone.utc).isoformat(),
        "backbone": config.get("backbone", "MobileNetV2"),
        "image_size": "x".join(map(str, config.get("image_size", [224, 224]))),
        "batch_size": config.get("batch_size", 32),
        "learning_rates": json.dumps(learning_rates, sort_keys=True),
        "epochs_run": len(history.get("loss", [])),
        "augmentation_summary": "horizontal flip, small rotation, brightness/contrast jitter, light zoom",
        "best_val_accuracy": best_accuracy,
        "best_val_loss": best_loss,
        "notes": f"TensorFlow {tf.__version__}; test set was not loaded.",
    }
    _append_experiment_log(root / "experiment_log.csv", log_row)
    return run_dir


def smoke_test(output_dir: str | Path) -> Path:
    """Train one epoch on a tiny synthetic dataset without downloading weights."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    from PIL import Image
    import pandas as pd

    rows = []
    for index in range(4):
        filename = f"image_{index}.png"
        Image.new("RGB", (16, 16), (index * 40, 20, 80)).save(raw / filename)
        rows.append({"image_filename": filename, "species_code": "durian", "split": "train"})
    for index in range(2):
        filename = f"val_{index}.png"
        Image.new("RGB", (16, 16), (20, index * 40, 80)).save(raw / filename)
        rows.append({"image_filename": filename, "species_code": "durian", "split": "val"})
    splits = output / "splits.csv"
    pd.DataFrame(rows).to_csv(splits, index=False)
    config = output / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "image_size: [32, 32]", "batch_size: 2", "seed: 1",
                "backbone: MobileNetV2", "dropout: 0.1",
                "learning_rates: {classifier: 0.001, fine_tuning: 0.0001}",
                "epochs: {frozen_backbone: 1, fine_tuning: 0}",
                "fine_tune_layers: 1",
                f"paths: {{raw_data: {raw.as_posix()}, experiments: {(output / 'experiments').as_posix()}}}",
                "class_order: [durian]",
            ]
        ),
        encoding="utf-8",
    )
    return train(config, "smoke", splits, weights=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ml/config.yaml"))
    parser.add_argument("--run-name", default="baseline_v1")
    parser.add_argument("--splits", type=Path, default=Path("data/metadata/splits.csv"))
    args = parser.parse_args()
    train(args.config, args.run_name, args.splits)


if __name__ == "__main__":
    main()
