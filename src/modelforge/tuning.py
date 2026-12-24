"""Development-only Optuna tuning over pre-existing CV folds."""
from __future__ import annotations

import time
import numpy as np
import optuna
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from .models import make_classifier
from .models import make_regressor

from .preprocess import make_estimator_pipeline


class SoftDeadline(Exception):
    """Deadline expired between fits; an active fit is never interrupted."""


def suggest(trial, algorithm):
    if algorithm == "logistic_regression":
        return {"C": trial.suggest_float("C", 0.001, 100, log=True), "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    if algorithm == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 200), "max_depth": trial.suggest_int("max_depth", 5, 20), "min_samples_split": trial.suggest_int("min_samples_split", 2, 20), "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10), "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]), "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    if algorithm == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 200), "max_depth": trial.suggest_int("max_depth", 3, 7), "learning_rate": trial.suggest_float("learning_rate", .01, .3, log=True), "subsample": trial.suggest_float("subsample", .6, 1.), "colsample_bytree": trial.suggest_float("colsample_bytree", .6, 1.), "reg_lambda": trial.suggest_float("reg_lambda", .001, 10., log=True)}
    raise ValueError(f"Unknown algorithm: {algorithm}")


def estimator(algorithm, parameters):
    """Backward-compatible alias for the shared classifier factory."""
    return make_classifier(algorithm, parameters)


def optimize(features, target, folds, algorithm, *, n_trials=15, timeout=600, clock=time.monotonic):
    """Optimize only supplied development data with a sequential seeded sampler."""
    if n_trials < 1 or timeout <= 0 or len(folds) != 5:
        raise ValueError("Positive trial count, timeout, and exactly five folds required")
    started = clock()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    def objective(trial):
        params = suggest(trial, algorithm)
        metrics = []
        try:
            for fold in folds:
                if clock() - started >= timeout:
                    raise SoftDeadline("Soft deadline reached before next fit")
                train, valid = fold["train_indices"], fold["validation_indices"]
                pipe = make_estimator_pipeline(features.iloc[train], estimator(algorithm, params))
                before = clock()
                pipe.fit(features.iloc[train], target[train])
                duration = clock() - before
                score = float(f1_score(target[valid], pipe.predict(features.iloc[valid]), average="macro", zero_division=0))
                metrics.append({"fold": fold["fold"], "macro_f1": score, "fit_seconds": duration})
                trial.set_user_attr("folds", metrics)
            return float(np.mean([entry["macro_f1"] for entry in metrics]))
        except SoftDeadline as exc:
            trial.set_user_attr("reason", str(exc))
            raise optuna.TrialPruned(str(exc)) from exc
        except Exception as exc:
            trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
            raise
    with threadpool_limits(limits=2):
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=1, catch=(Exception,))
    return study, clock() - started


def optimize_regression(features, target, folds, algorithm, *, n_trials=3, timeout=600):
    """Minimize mean fold RMSE; timeout is checked between fits."""
    from sklearn.metrics import root_mean_squared_error
    started = time.monotonic()
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    def objective(trial):
        if algorithm == "ridge":
            params = {"alpha": trial.suggest_float("alpha", 0.001, 100, log=True)}
        elif algorithm == "random_forest":
            params = {"n_estimators": trial.suggest_int("n_estimators", 50, 150), "max_depth": trial.suggest_int("max_depth", 5, 20)}
        elif algorithm == "xgboost":
            params = {"n_estimators": trial.suggest_int("n_estimators", 50, 150), "max_depth": trial.suggest_int("max_depth", 3, 7), "learning_rate": trial.suggest_float("learning_rate", .01, .3, log=True)}
        else:
            raise ValueError("Unsupported regression tuning algorithm")
        scores = []
        fold_results = []
        for fold in folds:
            if time.monotonic() - started >= timeout:
                raise optuna.TrialPruned("Soft deadline reached between fits")
            train, valid = fold["train_indices"], fold["validation_indices"]
            pipe = make_estimator_pipeline(features.iloc[train], make_regressor(algorithm, params))
            fit_started = time.monotonic()
            pipe.fit(features.iloc[train], target[train])
            fit_seconds = time.monotonic() - fit_started
            scores.append(float(root_mean_squared_error(target[valid], pipe.predict(features.iloc[valid]))))
            trial.set_user_attr("fold_rmse", scores)
            fold_results.append({"fold": fold["fold"], "rmse": scores[-1], "fit_seconds": fit_seconds})
            trial.set_user_attr("folds", fold_results)
        return float(np.mean(scores))
    with threadpool_limits(limits=2):
        study.optimize(objective, n_trials=n_trials, timeout=timeout, n_jobs=1, catch=(Exception,))
    return study, time.monotonic() - started
