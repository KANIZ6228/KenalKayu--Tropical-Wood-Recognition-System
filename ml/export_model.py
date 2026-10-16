"""Export a trained model and verify the exported artifact."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from ml.data import DataPipeline
from ml.choose_threshold import choose_threshold


def _metric_lines(evaluation_report: Path, run_id: str) -> list[str]:
    metrics_path = evaluation_report / "overall_metrics.csv"
    if not metrics_path.exists():
        return ["Test metrics: TODO - run ml.evaluate.py for this experiment."]
    metrics = pd.read_csv(metrics_path)
    test = metrics[metrics["split"] == "test"].set_index("metric")["value"]
    return [
        f"- Test accuracy: {float(test.get('accuracy', float('nan'))):.4f}",
        f"- Test macro F1: {float(test.get('macro_f1', float('nan'))):.4f}",
        f"- Test weighted F1: {float(test.get('weighted_f1', float('nan'))):.4f}",
        f"- Full evaluation report: `reports/evaluation/{run_id}/evaluation_report.md`",
    ]


def _write_model_card(
    path: Path,
    run_id: str,
    class_names: list[str],
    splits: pd.DataFrame,
    evaluation_report: Path,
) -> None:
    summary = (
        splits.groupby(["split"])
        .agg(images=("image_filename", "count"), samples=("sample_code", "nunique"))
        .reindex(["train", "val", "test"])
        .fillna(0)
    )
    summary_lines = [
        f"- {split}: {int(row.images)} images, {int(row.samples)} physical samples"
        for split, row in summary.iterrows()
    ]
    species = ", ".join(class_names)
    text = "\n".join(
        [
            "# KenalKayu model card",
            "",
            "## Intended use",
            "",
            "Research evaluation and prototype inference on images comparable to the collected CAIRO samples.",
            "This model is not a general wood identifier.",
            "",
            "## Recognised species",
            "",
            f"{species}.",
            "",
            "## Training data summary",
            "",
            *summary_lines,
            "",
            "## Split method",
            "",
            "Images were split by physical `sample_code`, so all images from a physical sample remain in exactly one split.",
            "Augmentation was applied only to the training split. The test split was reserved for final evaluation.",
            "",
            "## Test metrics",
            "",
            *_metric_lines(evaluation_report, run_id),
            "",
            "## Known limitations",
            "",
            "- Results apply only to the 10 listed species and the collected data.",
            "- Performance may not generalise to different cameras, preparation methods, lighting, or wood materials.",
            "- Metadata, source approval, and data quality affect interpretation.",
            "- Confidence thresholding does not make predictions reliable outside the collected domain.",
            "",
            "**Warning:** this is not a general wood identifier.",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")


def export_model(
    run_dir: str | Path,
    splits_path: str | Path = "data/metadata/splits.csv",
    models_dir: str | Path = "models",
    evaluation_root: str | Path = "reports/evaluation",
) -> Path:
    """Copy, document, and reload-check a trained model."""
    run_path = Path(run_dir).resolve()
    model_path = run_path / "model.keras"
    class_names_path = run_path / "class_names.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    if not class_names_path.exists():
        raise FileNotFoundError(f"Class names file not found: {class_names_path}")
    output = Path(models_dir)
    if not output.is_absolute():
        output = Path(__file__).resolve().parents[1] / output
    output.mkdir(parents=True, exist_ok=True)
    exported_model = output / "kenalkayu_model.keras"
    shutil.copy2(model_path, exported_model)
    shutil.copy2(class_names_path, output / "class_names.json")
    class_names = json.loads(class_names_path.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Class names file must contain a non-empty JSON list: {class_names_path}")

    project_root = Path(__file__).resolve().parents[1]
    splits_path = Path(splits_path)
    if not splits_path.is_absolute():
        splits_path = project_root / splits_path
    evaluation_root = Path(evaluation_root)
    if not evaluation_root.is_absolute():
        evaluation_root = project_root / evaluation_root
    pipeline = DataPipeline(splits_path, run_path / "config.yaml")
    rows = pipeline._rows_for_split("test")
    if len(rows) < 5:
        raise ValueError("At least five test images are required for export verification.")
    rows = rows.head(5)
    verification_dataset = pipeline.build_dataset("test", shuffle=False, augment=False)
    original = tf.keras.models.load_model(model_path, compile=False)
    exported = tf.keras.models.load_model(exported_model, compile=False)
    output_shape = original.output_shape
    output_count = output_shape[-1] if isinstance(output_shape, tuple) else None
    if output_count != len(class_names):
        raise ValueError(
            "Model output dimension does not match class_names.json: "
            f"model={output_count}, classes={len(class_names)}."
        )
    original_predictions = np.asarray(original.predict(verification_dataset, verbose=0))[:5]
    exported_predictions = np.asarray(exported.predict(verification_dataset, verbose=0))[:5]
    if not np.array_equal(original_predictions.argmax(axis=1), exported_predictions.argmax(axis=1)):
        raise AssertionError("Exported model predictions differ from the source model.")
    if not np.allclose(original_predictions, exported_predictions, rtol=1e-5, atol=1e-6):
        raise AssertionError("Exported model probability predictions differ from the source model.")

    splits = pd.read_csv(splits_path)
    choose_threshold(
        run_path,
        splits_path=splits_path,
        reports_root=evaluation_root,
        models_dir=output,
    )
    _write_model_card(
        output / "MODEL_CARD.md",
        run_path.name,
        class_names,
        splits,
        evaluation_root / run_path.name,
    )
    return exported_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Experiment directory containing model.keras")
    parser.add_argument("--splits", type=Path, default=Path("data/metadata/splits.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--evaluation-root", type=Path, default=Path("reports/evaluation"))
    args = parser.parse_args()
    print(export_model(args.run_dir, args.splits, args.models_dir, args.evaluation_root))


if __name__ == "__main__":
    main()
