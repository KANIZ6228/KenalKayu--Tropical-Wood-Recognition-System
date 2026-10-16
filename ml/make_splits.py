"""Create deterministic train/validation/test splits by physical sample."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Mapping

import pandas as pd
import yaml


SPLITS = ("train", "val", "test")


def _find_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    columns = {str(column).strip().lower(): str(column) for column in frame.columns}
    return next((columns[name] for name in names if name in columns), None)


def _require_column(frame: pd.DataFrame, names: tuple[str, ...], description: str) -> str:
    column = _find_column(frame, names)
    if column is None:
        raise ValueError(f"Metadata must contain a {description} column.")
    return column


def _read_exclusions(path: Path) -> set[str]:
    if not path.exists():
        return set()
    exclusions = pd.read_csv(path)
    column = _find_column(exclusions, ("image_filename", "filename", "file_name", "image"))
    if column is None:
        raise ValueError("Exclusions must contain an image_filename column.")
    return {Path(str(value)).name for value in exclusions[column].dropna()}


def _normalise_metadata(metadata: pd.DataFrame, excluded: set[str]) -> pd.DataFrame:
    filename_column = _require_column(
        metadata, ("image_filename", "filename", "file_name", "image"), "image filename"
    )
    sample_column = _require_column(
        metadata, ("sample_code", "sample", "sample_id"), "sample_code"
    )
    species_column = _find_column(metadata, ("species_code", "species", "label"))
    if species_column is None:
        raise ValueError("Metadata must contain a species_code or species column.")

    normalised = pd.DataFrame(
        {
            "image_filename": metadata[filename_column].map(lambda value: Path(str(value)).name),
            "species_code": metadata[species_column].astype("string").str.strip(),
            "sample_code": metadata[sample_column].astype("string").str.strip(),
        }
    )
    normalised = normalised[~normalised["image_filename"].isin(excluded)].copy()
    if normalised[["image_filename", "species_code", "sample_code"]].isna().any().any():
        raise ValueError("Metadata contains missing image_filename, species_code, or sample_code.")
    if (normalised[["image_filename", "species_code", "sample_code"]] == "").any().any():
        raise ValueError("Metadata contains empty image_filename, species_code, or sample_code.")
    duplicate_images = normalised["image_filename"].duplicated(keep=False)
    if duplicate_images.any():
        names = sorted(normalised.loc[duplicate_images, "image_filename"].unique())
        raise ValueError(f"Duplicate metadata image filenames: {', '.join(names[:5])}")
    return normalised.reset_index(drop=True)


def _sample_counts(sample_count: int, proportions: Mapping[str, float]) -> dict[str, int]:
    """Allocate samples to splits, keeping every split nonempty when possible."""
    if sample_count < 3:
        counts = {split: 0 for split in SPLITS}
        for index in range(sample_count):
            counts[SPLITS[index]] = 1
        return counts
    counts = {split: 1 for split in SPLITS}
    remaining = sample_count - 3
    raw = {split: remaining * proportions[split] for split in SPLITS}
    for split in sorted(SPLITS, key=lambda item: (-(raw[item] - int(raw[item])), SPLITS.index(item))):
        counts[split] += int(raw[split])
    for _ in range(sample_count - sum(counts.values())):
        counts[max(SPLITS, key=lambda split: raw[split] - int(raw[split]))] += 1
    return counts


def assign_sample_splits(
    metadata: pd.DataFrame,
    seed: int = 42,
    proportions: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Assign each metadata row to a split without splitting any sample."""
    proportions = proportions or {"train": 0.70, "val": 0.15, "test": 0.15}
    if set(proportions) != set(SPLITS):
        raise ValueError("Split proportions must define train, val, and test.")
    assignments: dict[str, str] = {}
    messages: list[str] = []
    for species, species_rows in metadata.groupby("species_code", sort=True):
        samples = sorted(species_rows["sample_code"].unique())
        sample_count = len(samples)
        if sample_count < 3:
            message = (
                f"WARNING: species {species!r} has only {sample_count} sample(s); "
                "three non-empty splits are impossible. "
                "Samples are assigned once in train, then val, then test order; "
                "no image-level fallback is used."
            )
            warnings.warn(message, UserWarning, stacklevel=2)
            print(message)
            messages.append(message)
        rng = __import__("numpy").random.default_rng(seed + sum(map(ord, str(species))))
        shuffled = list(samples)
        rng.shuffle(shuffled)
        counts = _sample_counts(sample_count, proportions)
        cursor = 0
        for split in SPLITS:
            for sample in shuffled[cursor:cursor + counts[split]]:
                assignments[sample] = split
            cursor += counts[split]

    result = metadata.copy()
    result["split"] = result["sample_code"].map(assignments)
    if result["split"].isna().any():
        raise AssertionError("Every metadata row must receive a split.")
    leakage = result.groupby("sample_code")["split"].nunique()
    if (leakage > 1).any():
        raise AssertionError("Sample leakage detected: a sample_code appears in multiple splits.")
    return result, messages


def _summary(frame: pd.DataFrame, warnings_found: list[str]) -> str:
    counts = (
        frame.groupby(["split", "species_code"])
        .agg(images=("image_filename", "count"), samples=("sample_code", "nunique"))
        .reset_index()
    )
    pivot = counts.pivot(index="species_code", columns="split", values=["images", "samples"]).fillna(0)
    lines = ["# Dataset splits summary", "", "Splits are assigned by `sample_code`; no sample appears in more than one split.", ""]
    if warnings_found:
        lines.extend(["## Warnings", ""] + [f"- {message}" for message in warnings_found] + [""])
    lines.extend(["## Counts by species", "", "| species_code | train images | train samples | val images | val samples | test images | test samples |", "|---|---:|---:|---:|---:|---:|---:|"])
    for species in sorted(frame["species_code"].unique()):
        values = [int(pivot.get((metric, split), pd.Series(dtype=float)).get(species, 0)) for split in SPLITS for metric in ("images", "samples")]
        lines.append(f"| {species} | " + " | ".join(map(str, values)) + " |")
    return "\n".join(lines) + "\n"


def make_splits(
    metadata_path: Path = Path("data/metadata/metadata.csv"),
    exclusions_path: Path = Path("data/metadata/exclusions.csv"),
    output_path: Path = Path("data/metadata/splits.csv"),
    summary_path: Path = Path("reports/splits_summary.md"),
    seed: int = 42,
) -> pd.DataFrame:
    """Read metadata, exclude flagged images, split by sample, and write reports."""
    metadata = _normalise_metadata(pd.read_csv(metadata_path), _read_exclusions(exclusions_path))
    result, split_warnings = assign_sample_splits(metadata, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    result[["image_filename", "species_code", "sample_code", "split"]].to_csv(output_path, index=False)
    summary_path.write_text(_summary(result, split_warnings), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata/metadata.csv"))
    parser.add_argument("--exclusions", type=Path, default=Path("data/metadata/exclusions.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/metadata/splits.csv"))
    parser.add_argument("--summary", type=Path, default=Path("reports/splits_summary.md"))
    parser.add_argument("--seed", type=int, default=None, help="Override seed from config.yaml.")
    parser.add_argument("--config", type=Path, default=Path("ml/config.yaml"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    make_splits(args.metadata, args.exclusions, args.output, args.summary, seed)


if __name__ == "__main__":
    main()
