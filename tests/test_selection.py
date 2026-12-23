import copy

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from modelforge.selection import rank_candidates, refit_development


def _reports():
    metrics = {k: {"mean": 0.7, "std": 0.1} for k in ("macro_f1", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall")}
    candidate = {"status": "completed", "metrics": metrics, "folds": [{"fold": i, "fit_seconds": 1.0} for i in range(5)]}
    common = {"dataset_hash": "d", "split_hash": "s", "cv_fold_hash": "f"}
    baseline = {**common, "baseline": {"metrics": {"macro_f1": {"mean": 0.5}}}}
    return baseline, {**common, "candidates": {"z": copy.deepcopy(candidate), "a": copy.deepcopy(candidate)}}


def test_ties_failures_and_baseline():
    baseline, report = _reports()
    report["candidates"]["z"]["folds"][0]["fit_seconds"] = 2
    report["candidates"]["bad"] = {"status": "failed", "folds": []}
    result = rank_candidates(baseline, report)
    assert [r["algorithm"] for r in result["leaderboard"]] == ["a", "z"]
    assert "bad" in result["excluded"] and not result["no_candidate_outperforms_baseline"]
    baseline["baseline"]["metrics"]["macro_f1"]["mean"] = 0.8
    assert rank_candidates(baseline, report)["no_candidate_outperforms_baseline"]


def test_hash_and_nonfinite_rejected():
    baseline, report = _reports()
    report["split_hash"] = "wrong"
    with pytest.raises(ValueError, match="split_hash"):
        rank_candidates(baseline, report)
    report["split_hash"] = "s"
    report["candidates"]["a"]["metrics"]["macro_f1"]["mean"] = float("nan")
    assert "a" in rank_candidates(baseline, report)["excluded"]


def test_refit_development_retains_schema_and_classes():
    x = pd.DataFrame({"value": [1., 2., 3., 4.], "category": ["a", "b", "a", "b"]})
    result = refit_development(x, pd.Series(["yes", "no", "yes", "no"]), DummyClassifier())
    assert result.schema.feature_names == ("value", "category")
    assert result.class_order == ("no", "yes")
    assert len(result.pipeline.predict(x)) == 4
