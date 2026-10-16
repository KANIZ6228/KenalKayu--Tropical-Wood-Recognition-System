"""Species catalog access for API responses."""

from __future__ import annotations

from pathlib import Path

from backend.data.species_info import SpeciesInfo, load_species_info


def load_species(path: str | Path) -> dict[str, SpeciesInfo]:
    return load_species_info(path)
