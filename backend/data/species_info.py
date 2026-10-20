"""Validated loading of approved species information."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator


CLASS_ORDER = (
    "durian",
    "gerutu",
    "jelutong",
    "keranji",
    "keruing",
    "machang",
    "medang",
    "perupok",
    "sesendok",
    "sinpoh",
)


class SpeciesSource(BaseModel):
    """An approved source for a species description."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)


class SpeciesInfo(BaseModel):
    """Display metadata for one configured species."""

    model_config = ConfigDict(extra="forbid")

    display_name: str = Field(min_length=1)
    botanical_name: str = Field(min_length=1)
    family: str | None = Field(default=None, min_length=1)
    wood_type: str | None = Field(default=None, min_length=1)
    description: str = Field(min_length=1)
    common_uses: list[str] = Field(default_factory=list)
    sources: list[SpeciesSource] = Field(default_factory=list)
    verified: bool = False
    notes: str | None = None

    @field_validator("description")
    @classmethod
    def description_requires_source(cls, value: str) -> str:
        if value.strip() and value.strip().upper() != "TODO":
            return value
        return value


class SpeciesInfoCatalog(BaseModel):
    """Species catalog keyed by the model's immutable class order."""

    model_config = ConfigDict(extra="forbid")

    species: dict[str, SpeciesInfo]


def _validate_catalog(
    raw: Mapping[str, object],
    expected_species: tuple[str, ...],
) -> SpeciesInfoCatalog:
    missing = [species for species in expected_species if species not in raw]
    extra = [species for species in raw if species not in expected_species]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing species: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected species: {', '.join(extra)}")
        raise ValueError("Invalid species catalog; " + "; ".join(details))

    catalog = SpeciesInfoCatalog(species=dict(raw))
    for species in expected_species:
        info = catalog.species[species]
        if info.description.strip() and not info.sources:
            raise ValueError(
                f"Species {species!r} has a description but no source. "
                "Add at least one approved source before startup."
            )
    return catalog


def load_species_info(
    path: str | Path = Path(__file__).with_name("species_info.json"),
    expected_species: tuple[str, ...] = CLASS_ORDER,
) -> dict[str, SpeciesInfo]:
    """Load and validate the catalog; raise before serving if it is invalid."""
    catalog_path = Path(path)
    try:
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not load species catalog {catalog_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("Species catalog root must be a JSON object.")
    return _validate_catalog(raw, expected_species).species
