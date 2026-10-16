import numpy as np

from ml.evaluate import calculate_metrics


def test_metric_calculation_known_example():
    result = calculate_metrics(
        y_true=np.array([0, 0, 1, 1]),
        y_pred=np.array([0, 1, 1, 1]),
        confidence=np.array([0.9, 0.8, 0.7, 0.95]),
        class_names=["durian", "gerutu"],
    )

    assert result["accuracy"] == 0.75
    assert result["macro_precision"] == 0.8333333333333333
    assert result["macro_recall"] == 0.75
    assert result["weighted_f1"] == 0.7333333333333334
    assert result["mean_confidence_correct"] == (0.9 + 0.7 + 0.95) / 3
    assert result["mean_confidence_incorrect"] == 0.8
    assert result["confusion_counts"].tolist() == [[1, 1], [0, 2]]
