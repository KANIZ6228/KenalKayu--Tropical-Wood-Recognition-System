import numpy as np

from ml.choose_threshold import propose_threshold, threshold_metrics


def test_threshold_metrics_use_answered_images_for_accuracy():
    metrics = threshold_metrics(
        np.array([0, 1, 1, 0]),
        np.array([0, 0, 1, 1]),
        np.array([0.95, 0.80, 0.60, 0.40]),
        np.array([0.30, 0.80, 0.90]),
    )

    assert metrics.loc[metrics["threshold"] == 0.8, "coverage"].item() == 0.5
    assert metrics.loc[metrics["threshold"] == 0.8, "accuracy"].item() == 0.5
    assert propose_threshold(metrics) == 0.9
