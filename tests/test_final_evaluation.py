import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from modelforge.final_evaluation import evaluate_binary, probability_for_positive, subgroup_errors


def test_metrics_calibration_and_probability_mapping():
    model = DummyClassifier(strategy="prior").fit([[0], [0], [0], [0]], [0, 0, 0, 1])
    probability, classes = probability_for_positive(model, [[0], [0]])
    assert classes == [0, 1]
    assert probability.tolist() == [0.25, 0.25]
    metrics = evaluate_binary([0, 1], [0, 0], probability)
    assert metrics["confusion_matrix"] == [[1, 0], [1, 0]]
    assert metrics["roc_auc"] == 0.5
    assert metrics["brier_score"] == pytest.approx(0.3125)
    assert metrics["calibration_curve"]["fraction_positive"] == [0.5]


def test_small_subgroups_suppressed():
    frame = pd.DataFrame({"sex": ["a", "b", "a"], "race": ["x", "x", "y"]})
    result = subgroup_errors(frame, [0, 1, 1], [0, 0, 1], min_samples=2)
    assert result["sex"]["b"]["error_rate"] is None
    assert result["race"]["x"]["error_rate"] == 0.5


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError, match="probabilities"):
        evaluate_binary([0, 1], [0, 1], [0.2, np.nan])


@pytest.mark.parametrize("predictions", [[0, 2], [0], [[0], [1]]])
def test_invalid_predictions_are_rejected(predictions):
    with pytest.raises(ValueError, match="aligned binary"):
        evaluate_binary([0, 1], predictions, [.2, .8])
