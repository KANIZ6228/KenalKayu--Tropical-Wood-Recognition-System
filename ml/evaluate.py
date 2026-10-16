"""Evaluate a trained KenalKayu model on validation and test data."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import tensorflow as tf

from ml.data import DataPipeline, load_config


def calculate_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    confidence: np.ndarray | list[float],
    class_names: list[str],
) -> dict[str, Any]:
    """Calculate aggregate, per-class, confusion, and reliability metrics."""
    true = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    scores = np.asarray(confidence, dtype=float)
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        true, predicted, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(
        true, predicted, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        true, predicted, average="weighted", zero_division=0
    )
    correct = true == predicted
    return {
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_species": pd.DataFrame(
            {
                "species": class_names,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support.astype(int),
            }
        ),
        "confusion_counts": confusion_matrix(true, predicted, labels=labels),
        "confusion_normalised": confusion_matrix(
            true, predicted, labels=labels, normalize="true"
        ),
        "mean_confidence_correct": float(scores[correct].mean()) if correct.any() else float("nan"),
        "mean_confidence_incorrect": float(scores[~correct].mean()) if (~correct).any() else float("nan"),
    }


def _plot_confusion(matrix: np.ndarray, labels: list[str], path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(float(matrix.max()), 1.0))
    figure.colorbar(image, ax=axis)
    axis.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
             xticklabels=labels, yticklabels=labels, xlabel="Predicted", ylabel="True",
             title=title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            text = f"{value:.2f}" if matrix.dtype.kind == "f" else str(int(value))
            axis.text(column, row, text, ha="center", va="center",
                      color="white" if value > threshold else "black")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _confidence_grid(
    rows: pd.DataFrame,
    image_root: Path,
    class_names: list[str],
    path: Path,
    title: str,
    limit: int = 20,
) -> None:
    """Render the most useful correct/incorrect confidence examples."""
    incorrect = rows[~rows["correct"]].sort_values("confidence", ascending=False).head(limit)
    correct = rows[rows["correct"]].sort_values("confidence", ascending=True).head(limit)
    selections = [(row, "wrong") for _, row in incorrect.iterrows()] + [
        (row, "correct") for _, row in correct.iterrows()
    ]
    if not selections:
        return
    columns = 5
    figure, axes = plt.subplots(
        (len(selections) + columns - 1) // columns, columns,
        figsize=(15, 3.3 * ((len(selections) + columns - 1) // columns)),
        squeeze=False,
    )
    for axis, (row, category) in zip(axes.flat, selections):
        try:
            with Image.open(image_root / str(row["image_filename"])) as image:
                axis.imshow(image.convert("RGB"))
        except (OSError, ValueError):
            axis.text(0.5, 0.5, "image unavailable", ha="center", va="center")
        axis.set_title(
            f"{category}\ntrue: {class_names[int(row['true_label'])]}\n"
            f"pred: {class_names[int(row['predicted_label'])]} ({row['confidence']:.2f})",
            fontsize=8,
        )
        axis.axis("off")
    for axis in axes.flat[len(selections):]:
        axis.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _training_test_warning(experiment_root: Path, run_id: str) -> None:
    log_path = experiment_root / "experiment_log.csv"
    if not log_path.exists():
        return
    log = pd.read_csv(log_path).fillna("")
    if "notes" not in log.columns:
        return
    suspicious = []
    for _, row in log.iterrows():
        notes = str(row["notes"]).lower()
        says_not_used = any(phrase in notes for phrase in ("test set was not", "test set not", "test set untouched"))
        if ("test" in notes and not says_not_used) or "test_used=true" in notes:
            suspicious.append(str(row.get("run_id", "")))
    if suspicious:
        message = "WARNING: experiment log indicates the test set may have been used during training: " + ", ".join(suspicious)
        warnings.warn(message, UserWarning, stacklevel=2)
        print(message)


def _metrics_markdown(results: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# Evaluation report",
        "",
        "These results apply only to the 10 tropical wood species and the collected CAIRO data; "
        "they are not evidence of general wood-species recognition.",
        "",
    ]
    for split, result in results.items():
        per_species = result["per_species"]
        table = [
            "| species | precision | recall | f1 | support |",
            "|---|---:|---:|---:|---:|",
        ]
        table.extend(
            f"| {row.species} | {row.precision:.4f} | {row.recall:.4f} | "
            f"{row.f1:.4f} | {int(row.support)} |"
            for row in per_species.itertuples()
        )
        lines.extend(
            [
                f"## {split.title()}",
                "",
                "| metric | value |",
                "|---|---:|",
            ]
        )
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                    "weighted_precision", "weighted_recall", "weighted_f1",
                    "mean_confidence_correct", "mean_confidence_incorrect"):
            lines.append(f"| {key.replace('_', ' ')} | {result[key]:.4f} |")
        lines.extend(["", "### Per-species metrics", ""] + table + [""])
    return "\n".join(lines) + "\n"


def evaluate(
    run_dir: str | Path,
    splits_path: str | Path = "data/metadata/splits.csv",
    reports_root: str | Path = "reports/evaluation",
) -> Path:
    """Evaluate one experiment model on validation and test splits."""
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    config = load_config(config_path)
    run_id = run_dir.name
    output = Path(reports_root) / run_id
    output.mkdir(parents=True, exist_ok=True)
    experiment_root = run_dir.parent
    _training_test_warning(experiment_root, run_id)
    model = tf.keras.models.load_model(run_dir / "model.keras", compile=False)
    pipeline = DataPipeline(splits_path, config_path)
    results: dict[str, dict[str, Any]] = {}
    per_sample_frames = []
    for split in ("val", "test"):
        rows = pipeline._rows_for_split(split)
        dataset = pipeline.build_dataset(split, shuffle=False, augment=False)
        probabilities = np.asarray(model.predict(dataset, verbose=0))
        predicted = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        true = rows["_label"].to_numpy(dtype=int)
        result = calculate_metrics(true, predicted, confidence, pipeline.class_names)
        results[split] = result
        result["per_species"].assign(split=split).to_csv(
            output / f"{split}_per_species.csv", index=False
        )
        _plot_confusion(
            result["confusion_counts"], pipeline.class_names,
            output / f"{split}_confusion_counts.png", f"{split.title()} confusion matrix (counts)",
        )
        _plot_confusion(
            result["confusion_normalised"], pipeline.class_names,
            output / f"{split}_confusion_normalised.png",
            f"{split.title()} confusion matrix (normalised)",
        )
        predictions = rows[["image_filename", "sample_code"]].copy()
        predictions["true_label"] = true
        predictions["predicted_label"] = predicted
        predictions["confidence"] = confidence
        predictions["correct"] = true == predicted
        _confidence_grid(
            predictions, pipeline._image_root, pipeline.class_names,
            output / f"{split}_confidence_examples.png",
            f"{split.title()} confidence examples",
        )
        sample_accuracy = predictions.groupby("sample_code").agg(
            image_count=("image_filename", "count"),
            correct_images=("correct", "sum"),
            accuracy=("correct", "mean"),
        ).reset_index()
        sample_accuracy.insert(0, "split", split)
        per_sample_frames.append(sample_accuracy)

    pd.DataFrame(
        [
            {"split": split, "metric": key, "value": result[key]}
            for split, result in results.items()
            for key in (
                "accuracy", "macro_precision", "macro_recall", "macro_f1",
                "weighted_precision", "weighted_recall", "weighted_f1",
                "mean_confidence_correct", "mean_confidence_incorrect",
            )
        ]
    ).to_csv(output / "overall_metrics.csv", index=False)
    pd.concat(per_sample_frames, ignore_index=True).to_csv(
        output / "per_sample_accuracy.csv", index=False
    )
    (output / "evaluation_report.md").write_text(_metrics_markdown(results), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Experiment directory containing model.keras and config.yaml")
    parser.add_argument("--splits", type=Path, default=Path("data/metadata/splits.csv"))
    parser.add_argument("--reports-root", type=Path, default=Path("reports/evaluation"))
    args = parser.parse_args()
    evaluate(args.run_dir, args.splits, args.reports_root)


if __name__ == "__main__":
    main()
