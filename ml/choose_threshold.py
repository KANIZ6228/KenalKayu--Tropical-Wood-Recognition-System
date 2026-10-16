"""Choose an abstention threshold from validation predictions only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from ml.data import DataPipeline, load_config


def threshold_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    confidences: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Calculate selective accuracy and coverage for each confidence threshold."""
    values = thresholds if thresholds is not None else np.round(np.arange(0.30, 0.951, 0.01), 2)
    rows: list[dict[str, float]] = []
    for threshold in values:
        answered = confidences >= threshold
        count = int(answered.sum())
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": float((predicted_labels[answered] == true_labels[answered]).mean())
                if count
                else float("nan"),
                "coverage": float(answered.mean()) if len(answered) else 0.0,
                "answered_images": count,
            }
        )
    return pd.DataFrame(rows)


def propose_threshold(metrics: pd.DataFrame) -> float:
    """Choose the most accurate threshold, breaking ties toward higher coverage."""
    eligible = metrics[metrics["answered_images"] > 0].dropna(subset=["accuracy"])
    if eligible.empty:
        raise ValueError("No validation images were answered at any threshold.")
    selected = eligible.sort_values(
        ["accuracy", "coverage", "threshold"],
        ascending=[False, False, True],
    ).iloc[0]
    return float(selected["threshold"])


def _validation_predictions(
    run_dir: Path,
    splits_path: Path,
) -> tuple[DataPipeline, np.ndarray, np.ndarray, np.ndarray]:
    """Load the model and obtain ordered validation predictions only."""
    config_path = run_dir / "config.yaml"
    pipeline = DataPipeline(splits_path, config_path)
    validation_rows = pipeline._rows_for_split("val")
    if validation_rows.empty:
        raise ValueError("The validation split is empty; cannot choose a threshold.")
    model = tf.keras.models.load_model(run_dir / "model.keras", compile=False)
    dataset = pipeline.build_dataset("val", shuffle=False, augment=False)
    probabilities = np.asarray(model.predict(dataset, verbose=0))
    return (
        pipeline,
        validation_rows["_label"].to_numpy(dtype=np.int32),
        probabilities.argmax(axis=1),
        probabilities.max(axis=1),
    )


def choose_threshold(
    run_dir: str | Path,
    splits_path: str | Path = "data/metadata/splits.csv",
    reports_root: str | Path = "reports/threshold_selection",
    models_dir: str | Path = "models",
) -> float:
    """Select and persist a threshold using only validation predictions."""
    run_path = Path(run_dir)
    pipeline, true_labels, predicted_labels, confidences = _validation_predictions(
        run_path, Path(splits_path)
    )
    metrics = threshold_metrics(true_labels, predicted_labels, confidences)
    threshold = propose_threshold(metrics)
    report_dir = Path(reports_root) / run_path.name
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(report_dir / "accuracy_coverage.csv", index=False)
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(metrics["coverage"], metrics["accuracy"], marker="o", markersize=3)
    chosen = metrics.loc[metrics["threshold"] == threshold].iloc[0]
    axis.scatter([chosen["coverage"]], [chosen["accuracy"]], color="red", label=f"chosen {threshold:.2f}")
    axis.set(xlabel="Coverage (fraction answered)", ylabel="Accuracy on answered images",
             title="Validation accuracy-coverage curve")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(report_dir / "accuracy_coverage.png", dpi=160)
    plt.close(figure)

    config = load_config(run_path / "config.yaml")
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    inference_config: dict[str, Any] = {
        "confidence_threshold": threshold,
        "image_size": list(pipeline.image_size),
        "preprocess": f"{config.get('backbone', 'MobileNetV2')}.preprocess_input",
        "class_names": pipeline.class_names,
    }
    (models_path / "inference_config.json").write_text(
        json.dumps(inference_config, indent=2) + "\n", encoding="utf-8"
    )
    (report_dir / "threshold_summary.md").write_text(
        f"# Validation threshold selection\n\n"
        f"Proposed confidence threshold: **{threshold:.2f}**\n\n"
        "This threshold was selected using validation predictions only. "
        f"At this threshold, accuracy on answered images was "
        f"**{chosen['accuracy']:.4f}** with **{chosen['coverage']:.4f}** coverage.\n",
        encoding="utf-8",
    )
    return threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Experiment directory containing model.keras")
    parser.add_argument("--splits", type=Path, default=Path("data/metadata/splits.csv"))
    parser.add_argument("--reports-root", type=Path, default=Path("reports/threshold_selection"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    threshold = choose_threshold(args.run_dir, args.splits, args.reports_root, args.models_dir)
    print(f"Proposed validation confidence threshold: {threshold:.2f}")


if __name__ == "__main__":
    main()
