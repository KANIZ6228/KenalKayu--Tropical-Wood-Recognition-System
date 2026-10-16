import pytest

tf = pytest.importorskip("tensorflow")

from ml.train import smoke_test


def test_smoke_training_writes_model_artifacts(tmp_path):
    run_dir = smoke_test(tmp_path)

    assert (run_dir / "model.keras").exists()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "training_curves.png").exists()
    assert (run_dir / "class_names.json").exists()
