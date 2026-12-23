import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from modelforge.tuning import optimize, suggest
from scripts.run_tuning import choose_default_or_tuned


def fixture_data():
    x = pd.DataFrame({"feature": np.arange(30, dtype=float)})
    y = np.array([0, 1] * 15)
    folds = [{"fold": i, "train_indices": train.tolist(), "validation_indices": val.tolist()} for i, (train, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))]
    return x, y, folds


@pytest.mark.parametrize("algorithm", ["logistic_regression", "random_forest", "xgboost"])
def test_seeded_search_spaces(algorithm):
    def sampled():
        s = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
        t = s.ask()
        return suggest(t, algorithm)
    assert sampled() == sampled()


def test_fold_reuse_and_reproducibility():
    x, y, folds = fixture_data()
    first, _ = optimize(x, y, folds, "logistic_regression", n_trials=1, timeout=60)
    second, _ = optimize(x, y, folds, "logistic_regression", n_trials=1, timeout=60)
    assert first.best_trial.params == second.best_trial.params
    assert first.best_value == second.best_value
    assert [f["fold"] for f in first.best_trial.user_attrs["folds"]] == list(range(5))


def test_timeout_before_fit_and_failure(monkeypatch):
    import modelforge.tuning as tuning
    x, y, folds = fixture_data()
    times = iter([0, 601])
    monkeypatch.setattr(optuna.study.Study, "optimize", lambda self, objective, **kwargs: objective(self.ask()))
    with pytest.raises(optuna.TrialPruned):
        tuning.optimize(x, y, folds, "logistic_regression", n_trials=1, timeout=600, clock=lambda: next(times))


def test_default_fallback():
    study = optuna.create_study()
    selection = {"leaderboard": [{"algorithm": "default", "parameters": {}, "metrics": {"macro_f1": {"mean": .9}}}]}
    assert choose_default_or_tuned(selection, "xgboost", study)["algorithm"] == "default"


def test_trial_failure_is_recorded(monkeypatch):
    import modelforge.tuning as tuning
    x, y, folds = fixture_data()
    def fail(*args, **kwargs):
        raise ValueError("synthetic fit failure")
    monkeypatch.setattr(tuning, "make_estimator_pipeline", fail)
    study, _ = optimize(x, y, folds, "logistic_regression", n_trials=1, timeout=60)
    assert study.trials[0].state == optuna.trial.TrialState.FAIL
    assert "synthetic fit failure" in study.trials[0].user_attrs["error"]


def test_synthetic_holdout_is_never_fitted(monkeypatch):
    import modelforge.tuning as tuning
    x, y, folds = fixture_data()
    held_out = pd.DataFrame({"feature": [9999.0]})
    original = tuning.make_estimator_pipeline
    observed = []
    def inspect(training, model):
        observed.extend(training["feature"].tolist())
        assert set(training["feature"]).isdisjoint(held_out["feature"])
        return original(training, model)
    monkeypatch.setattr(tuning, "make_estimator_pipeline", inspect)
    study, _ = optimize(x, y, folds, "logistic_regression", n_trials=1, timeout=60)
    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE
    assert observed and 9999.0 not in observed
