import pandas as pd
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from ml.data import DataPipeline


def _pipeline(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for index, label in enumerate(("durian", "gerutu")):
        Image.new("RGB", (12, 10), color=(index * 100, 20, 30)).save(raw / f"{label}.jpg")
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "image_size: [8, 8]",
                "batch_size: 2",
                "seed: 42",
                "backbone: MobileNetV2",
                "paths:",
                f"  raw_data: {raw.as_posix()}",
                "class_order: [durian, gerutu]",
            ]
        ),
        encoding="utf-8",
    )
    splits = tmp_path / "splits.csv"
    pd.DataFrame(
        [
            {"image_filename": "durian.jpg", "species_code": "durian", "sample_code": "D1", "split": "train"},
            {"image_filename": "gerutu.jpg", "species_code": "gerutu", "sample_code": "G1", "split": "val"},
        ]
    ).to_csv(splits, index=False)
    return DataPipeline(splits, config)


def test_pipeline_shapes_and_dtypes(tmp_path):
    pipeline = _pipeline(tmp_path)

    images, labels = next(iter(pipeline.build_dataset("train", shuffle=True, augment=True)))

    assert images.shape == (1, 8, 8, 3)
    assert images.dtype == tf.float32
    assert labels.shape == (1,)
    assert labels.dtype == tf.int32


def test_validation_and_test_reject_augmentation_and_shuffle(tmp_path):
    pipeline = _pipeline(tmp_path)

    with pytest.raises(ValueError):
        pipeline.build_dataset("val", shuffle=True)
    with pytest.raises(ValueError):
        pipeline.build_dataset("val", augment=True)
    with pytest.raises(ValueError):
        pipeline.build_dataset("test", shuffle=True)
