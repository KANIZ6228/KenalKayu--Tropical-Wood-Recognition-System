import pandas as pd

from ml.make_splits import assign_sample_splits


def _metadata() -> pd.DataFrame:
    rows = []
    for species in ("durian", "gerutu"):
        for sample_number in range(1, 7):
            for image_number in range(2):
                rows.append(
                    {
                        "image_filename": f"{species}_{sample_number}_{image_number}.jpg",
                        "species_code": species,
                        "sample_code": f"{species}-{sample_number}",
                    }
                )
    return pd.DataFrame(rows)


def test_assignments_have_no_sample_leakage():
    result, _ = assign_sample_splits(_metadata(), seed=17)

    assert result.groupby("sample_code")["split"].nunique().max() == 1
    assert set(result["split"]) == {"train", "val", "test"}


def test_assignments_are_deterministic_for_same_seed():
    first, first_warnings = assign_sample_splits(_metadata(), seed=17)
    second, second_warnings = assign_sample_splits(_metadata(), seed=17)

    assert first["split"].tolist() == second["split"].tolist()
    assert first_warnings == second_warnings == []
