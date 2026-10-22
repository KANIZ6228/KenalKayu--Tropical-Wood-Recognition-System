"""Read-only dataset quality audit for KenalKayu images and metadata."""

from __future__ import annotations

import argparse
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageStat


SPECIES = (
    "durian",
    "gerutu",
    "jelutong",
    "keranji",
    "keruing",
    "machang",
    "medang",
    "perupok",
    "sesendok",
    "simpoh",
)
SPECIES_CODES = {name: f"{index:02d}" for index, name in enumerate(SPECIES, 1)}
SPECIES_ALIASES = {
    "dur": "durian",
    "gt": "gerutu",
    "je": "jelutong",
    "kr": "keranji",
    "ku": "keruing",
    "ma": "machang",
    "md": "medang",
    "pp": "perupok",
    "ss": "sesendok",
    "sh": "simpoh",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ImageAudit:
    path: Path
    filename: str
    sha256: str | None = None
    perceptual_hash: str | None = None
    width: int | None = None
    height: int | None = None
    image_format: str | None = None
    blur_variance: float | None = None
    brightness: float | None = None
    error: str | None = None


def file_hash(path: Path) -> str:
    """Return the SHA-256 digest of a file without changing it."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(image: Image.Image, hash_size: int = 8) -> str:
    """Return an average perceptual hash with a small brightness signature."""
    grayscale = image.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(grayscale, dtype=np.float32)
    average = float(pixels.mean())
    bits = (pixels >= average).flatten()
    shape_hash = "".join(
        f"{int(''.join('1' if bit else '0' for bit in bits[i:i + 4]), 2):x}"
        for i in range(0, len(bits), 4)
    )
    brightness_signature = f"{round(average / 255 * 15):x}"
    return brightness_signature + shape_hash


def laplacian_variance(image: Image.Image) -> float:
    """Estimate sharpness using the variance of a 3x3 Laplacian."""
    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    padded = np.pad(grayscale, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4 * padded[1:-1, 1:-1]
    )
    return float(laplacian.var())


def _column(frame: pd.DataFrame, names: Iterable[str]) -> str | None:
    lowered = {str(column).strip().lower(): str(column) for column in frame.columns}
    return next((lowered[name] for name in names if name in lowered), None)


def _normalise_species(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in SPECIES:
        return text
    compact = re.sub(r"[^a-z0-9]", "", text)
    if compact in SPECIES_ALIASES:
        return SPECIES_ALIASES[compact]
    match = re.match(r"^(?:0?([1-9]|10))\s*[-_: ]?\s*(\w+)?$", text)
    if match and int(match.group(1)) <= len(SPECIES):
        return SPECIES[int(match.group(1)) - 1]
    return None


def species_from_filename(filename: str) -> str | None:
    """Infer a species from a filename or one of its path components."""
    tokens = re.findall(r"[a-z]+", Path(filename).stem.lower())
    for token in tokens:
        if token in SPECIES:
            return token
        if token in SPECIES_ALIASES:
            return SPECIES_ALIASES[token]
    return None


def _relative_filename(value: object) -> str:
    return Path(str(value)).name if not pd.isna(value) else ""


def _metadata_path(row: pd.Series, filename_column: str) -> str:
    path_column = next(
        (column for column in ("filepath", "path", "image_path") if column in row.index),
        None,
    )
    value = row[path_column] if path_column else row[filename_column]
    return str(value) if not pd.isna(value) else ""


def _audit_image(path: Path) -> ImageAudit:
    try:
        digest = file_hash(path)
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return ImageAudit(
                path=path,
                filename=path.name,
                sha256=digest,
                perceptual_hash=perceptual_hash(image),
                width=image.width,
                height=image.height,
                image_format=image.format,
                blur_variance=laplacian_variance(image),
                brightness=float(ImageStat.Stat(image.convert("L")).mean[0]),
            )
    except (OSError, ValueError) as error:
        return ImageAudit(path=path, filename=path.name, error=str(error))


def _hamming_distance(first: str, second: str) -> int:
    return sum(a != b for a, b in zip(bin(int(first, 16))[2:].zfill(len(first) * 4),
                                       bin(int(second, 16))[2:].zfill(len(second) * 4)))


def _find_near_duplicates(audits: list[ImageAudit], threshold: int) -> dict[str, set[str]]:
    valid = [audit for audit in audits if audit.perceptual_hash]
    matches: dict[str, set[str]] = defaultdict(set)
    for index, first in enumerate(valid):
        for second in valid[index + 1:]:
            if _hamming_distance(first.perceptual_hash or "", second.perceptual_hash or "") <= threshold:
                matches[first.filename].add(second.filename)
                matches[second.filename].add(first.filename)
    return matches


def _resolve_raw_path(raw_dir: Path, metadata_value: str, filename: str) -> Path | None:
    candidates = [raw_dir / metadata_value, raw_dir / filename]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = list(raw_dir.rglob(filename))
    return matches[0] if matches else None


def _add_flag(flags: dict[str, list[str]], filename: str, reason: str) -> None:
    if reason not in flags[filename]:
        flags[filename].append(reason)


def _plot_balance(balance: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    balance.plot.bar(x="species", y="image_count", ax=axes[0], legend=False, color="#356859")
    balance.plot.bar(x="species", y="sample_count", ax=axes[1], legend=False, color="#74b49b")
    axes[0].set_title("Images per species")
    axes[1].set_title("Samples per species")
    for axis in axes:
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def run_audit(
    metadata_path: Path,
    raw_dir: Path,
    output_dir: Path,
    min_width: int = 224,
    min_height: int = 224,
    blur_threshold: float = 50.0,
    dark_threshold: float = 20.0,
    overexposed_threshold: float = 235.0,
    near_duplicate_distance: int = 5,
    minimum_samples: int = 5,
    minimum_images: int = 5,
) -> None:
    """Run the audit and write reports under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(metadata_path)
    filename_column = _column(metadata, ("image_filename", "filename", "file_name", "image"))
    if not filename_column:
        raise ValueError("Metadata must contain an image filename column.")
    species_code_column = _column(metadata, ("species_code", "code"))
    species_name_column = _column(metadata, ("species_name", "species", "label"))
    sample_column = _column(metadata, ("sample_code", "sample", "sample_id"))
    session_column = _column(metadata, ("session_id", "session"))

    metadata_filenames = [_relative_filename(value) for value in metadata[filename_column]]
    raw_paths = sorted(path for path in raw_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    raw_by_name: dict[str, list[Path]] = defaultdict(list)
    for path in raw_paths:
        raw_by_name[path.name].append(path)
    flags: dict[str, list[str]] = defaultdict(list)
    resolved: dict[str, Path] = {}
    for _, row in metadata.iterrows():
        filename = _relative_filename(row[filename_column])
        path = _resolve_raw_path(raw_dir, _metadata_path(row, filename_column), filename)
        if path is None:
            _add_flag(flags, filename, "missing_image_file")
        else:
            resolved[filename] = path
        declared_name = _normalise_species(row[species_name_column]) if species_name_column else None
        declared_code = str(row[species_code_column]).strip().lower() if species_code_column and not pd.isna(row[species_code_column]) else None
        if declared_name and declared_code and declared_code not in {SPECIES_CODES[declared_name], declared_name}:
            _add_flag(flags, filename, "species_code_name_mismatch")
        filename_species = species_from_filename(filename)
        if declared_name and filename_species and declared_name != filename_species:
            _add_flag(flags, filename, "species_name_filename_mismatch")
        if declared_code and filename_species and declared_code not in {SPECIES_CODES[filename_species], filename_species, filename_species[:2]}:
            _add_flag(flags, filename, "species_code_filename_mismatch")

    metadata_name_set = set(metadata_filenames)
    for path in raw_paths:
        if path.name not in metadata_name_set:
            _add_flag(flags, path.name, "image_without_metadata_row")

    audits = [_audit_image(path) for path in raw_paths]
    audit_by_name = {audit.filename: audit for audit in audits}
    exact_groups: dict[str, list[str]] = defaultdict(list)
    for audit in audits:
        if audit.sha256:
            exact_groups[audit.sha256].append(audit.filename)
        if audit.error:
            _add_flag(flags, audit.filename, "unreadable_or_corrupt_image")
            continue
        if (audit.width or 0) < min_width or (audit.height or 0) < min_height:
            _add_flag(flags, audit.filename, "below_minimum_resolution")
        if (audit.blur_variance or 0) < blur_threshold:
            _add_flag(flags, audit.filename, "very_blurry")
        if (audit.brightness or 0) < dark_threshold:
            _add_flag(flags, audit.filename, "very_dark")
        if (audit.brightness or 0) > overexposed_threshold:
            _add_flag(flags, audit.filename, "overexposed")
    for group in exact_groups.values():
        if len(group) > 1:
            for filename in group:
                _add_flag(flags, filename, "exact_duplicate")
    for filename in _find_near_duplicates(audits, near_duplicate_distance):
        _add_flag(flags, filename, "near_duplicate")

    sizes = {(audit.width, audit.height) for audit in audits if not audit.error}
    formats = {audit.image_format for audit in audits if not audit.error}
    if len(sizes) > 1:
        for audit in audits:
            if not audit.error:
                _add_flag(flags, audit.filename, "inconsistent_image_size")
    if len(formats) > 1:
        for audit in audits:
            if not audit.error:
                _add_flag(flags, audit.filename, "inconsistent_image_format")

    rows = []
    for _, row in metadata.iterrows():
        filename = _relative_filename(row[filename_column])
        audit = audit_by_name.get(filename)
        species = (_normalise_species(row[species_name_column]) if species_name_column else None) or species_from_filename(filename) or "unknown"
        sample = str(row[sample_column]) if sample_column and not pd.isna(row[sample_column]) else Path(filename).stem.rsplit(" ", 1)[0]
        session = str(row[session_column]) if session_column and not pd.isna(row[session_column]) else ""
        rows.append({"species": species, "sample_code": sample, "session_id": session, "image_count": int(audit is not None)})
    inventory = pd.DataFrame(rows)
    if inventory.empty:
        inventory = pd.DataFrame(columns=["species", "sample_code", "session_id", "image_count"])
    else:
        inventory = inventory.groupby(["species", "sample_code", "session_id"], as_index=False)["image_count"].sum()
    inventory.to_csv(output_dir / "dataset_inventory.csv", index=False)
    balance = inventory.groupby("species", as_index=False).agg(
        image_count=("image_count", "sum"),
        sample_count=("sample_code", "nunique"),
    )
    balance = balance.set_index("species").reindex(SPECIES, fill_value=0).reset_index()
    balance.to_csv(output_dir / "class_balance.csv", index=False)
    _plot_balance(balance, output_dir / "class_balance.png")

    exclusions = [{"image_filename": filename, "reason": reason} for filename, reasons in sorted(flags.items()) for reason in reasons]
    pd.DataFrame(exclusions, columns=["image_filename", "reason"]).to_csv(output_dir / "exclusions_candidates.csv", index=False)
    sparse = balance[(balance["sample_count"] < minimum_samples) | (balance["image_count"] < minimum_images)]
    summary = [
        "# Dataset audit summary",
        "",
        f"- Metadata rows: {len(metadata)}",
        f"- Image files found: {len(raw_paths)}",
        f"- Flagged image/reason pairs: {len(exclusions)}",
        "",
        "## Species with too few samples or images",
        "",
    ]
    if sparse.empty:
        summary.append("None.")
    else:
        summary.extend(
            f"- **{row.species}**: {int(row.sample_count)} samples, {int(row.image_count)} images"
            for row in sparse.itertuples()
        )
    (output_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        dest="metadata_path",
        type=Path,
        default=Path("data/metadata/metadata.csv"),
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/dataset_audit"))
    parser.add_argument("--min-width", type=int, default=224)
    parser.add_argument("--min-height", type=int, default=224)
    parser.add_argument("--blur-threshold", type=float, default=50.0)
    parser.add_argument("--dark-threshold", type=float, default=20.0)
    parser.add_argument("--overexposed-threshold", type=float, default=235.0)
    parser.add_argument("--near-duplicate-distance", type=int, default=5)
    parser.add_argument("--minimum-samples", type=int, default=5)
    parser.add_argument("--minimum-images", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_audit(**vars(args))


if __name__ == "__main__":
    main()
