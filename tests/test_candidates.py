"""Candidate experiment provenance checks."""
import json
from pathlib import Path

import pytest
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

from scripts.run_candidates import run, fit_candidates
from modelforge.selection import rank_candidates, refit_development
from modelforge.train import create_stratified_folds
from modelforge.split import split_dataset
from modelforge.data import load_and_validate_csv


def test_rejects_dataset_hash_mismatch(tmp_path: Path) -> None:
    dataset = tmp_path / "data.csv"
    dataset.write_text("feature,target\n" + "".join(f"{i},{i % 2}\n" for i in range(40)))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"dataset_hash": "wrong", "split_hash": "wrong"}))
    with pytest.raises(ValueError, match="hash"):
        run(dataset, baseline, tmp_path / "report.json")


class FailingClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise RuntimeError("intentional failure")


def _fixture():
    # The separately held-out sentinel is never passed to training or refitting.
    x = pd.DataFrame({"value": list(range(20))})
    y = np.array([0, 1] * 10)
    folds = create_stratified_folds(x.assign(target=y), target_column="target", row_ids=[str(i) for i in range(20)])
    return x, y, folds


def test_failure_partial_results_and_parameter_propagation():
    x, y, manifest = _fixture()
    results, _ = fit_candidates(x, y, manifest["folds"], {"failed": FailingClassifier(), "dummy": DummyClassifier(strategy="most_frequent")})
    assert results["failed"]["status"] == "failed"
    assert results["dummy"]["parameters"]["strategy"] == "most_frequent"
    assert results["dummy"]["folds"][0]["preprocessing"]["steps"]["numeric"]["columns"] == ["value"]
    common = {"dataset_hash": "d", "split_hash": "s", "cv_fold_hash": "f"}
    baseline = {**common, "baseline": {"metrics": {"macro_f1": {"mean": 0.1}}}}
    report = rank_candidates(baseline, {**common, "candidates": results})
    assert report["leaderboard"][0]["parameters"] == results["dummy"]["parameters"]
    results["dummy"]["folds"].pop()
    assert not rank_candidates(baseline, {**common, "candidates": results})["leaderboard"]


def test_deadline_blocks_all_later_fits(monkeypatch):
    x, y, manifest = _fixture()
    import scripts.run_candidates as runner
    original = runner.make_estimator_pipeline
    calls = []
    def factory(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(runner, "make_estimator_pipeline", factory)
    times = iter([0, 0, 0, 1, 601, 602, 603])
    results, _ = fit_candidates(x, y, manifest["folds"], {"first": DummyClassifier(), "second": DummyClassifier()}, clock=lambda: next(times))
    assert len(calls) == 1
    assert [r["status"] for r in results.values()] == ["deadline_exceeded", "deadline_exceeded"]
    assert len(results["first"]["folds"]) == 1 and not results["second"]["folds"]


def test_reproducible_metrics_folds_and_refit_uses_only_supplied_rows():
    x, y, manifest = _fixture()
    first, _ = fit_candidates(x, y, manifest["folds"], {"dummy": DummyClassifier(strategy="most_frequent")})
    second, _ = fit_candidates(x, y, manifest["folds"], {"dummy": DummyClassifier(strategy="most_frequent")})
    assert first["dummy"]["metrics"] == second["dummy"]["metrics"]
    assert create_stratified_folds(x.assign(target=y), target_column="target", row_ids=[str(i) for i in range(20)]) == manifest
    a = refit_development(x, pd.Series(y), DummyClassifier(strategy="most_frequent"))
    b = refit_development(x, pd.Series(y), DummyClassifier(strategy="most_frequent"))
    assert np.array_equal(a.pipeline.predict(x), b.pipeline.predict(x))
    assert a.pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scaler"].n_samples_seen_ == len(x)


def test_synthetic_holdout_never_reaches_fit_or_selection(monkeypatch):
    import scripts.run_candidates as runner
    lines = ["value,target"] + [f"{i},{i % 2}" for i in range(40)]
    data = load_and_validate_csv(("\n".join(lines) + "\n").encode(), target_column="target")
    split = split_dataset(data)
    development = split.development.reset_index(drop=True)
    x = development[["value"]]
    y = development["target"].to_numpy()
    held_values = set(split.holdout["value"])
    manifest = create_stratified_folds(development, target_column="target", row_ids=split.manifest["development_row_ids"])
    original = runner.make_estimator_pipeline
    def checking_factory(train, estimator):
        assert set(train["value"]).isdisjoint(held_values)
        return original(train, estimator)
    monkeypatch.setattr(runner, "make_estimator_pipeline", checking_factory)
    results, _ = fit_candidates(x, y, manifest["folds"], {"dummy": DummyClassifier()})
    common = {"dataset_hash": "d", "split_hash": "s", "cv_fold_hash": "f"}
    baseline = {**common, "baseline": {"metrics": {"macro_f1": {"mean": 0.1}}}}
    assert rank_candidates(baseline, {**common, "candidates": results})["selected"] == "dummy"
    refitted = refit_development(x, development["target"], DummyClassifier())
    scaler = refitted.pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(development)
    assert scaler.mean_[0] == pytest.approx(x["value"].mean())
