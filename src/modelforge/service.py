"""Reusable local binary AutoML orchestration, independent of UI frameworks.

Run directories and model roots must be trusted and access controlled. Joblib
deserialization is unsafe for untrusted inputs, even with checksums.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .artifacts import load_bundle, publish_bundle
from .config import AppConfig
from .data import ValidationError, load_and_validate_csv
from .evaluate import classification_metrics, summarize_fold_metrics
from .final_evaluation import evaluate_binary, probability_for_positive
from .preprocess import infer_feature_schema, make_estimator_pipeline
from .models import DEFAULT_PARAMETERS, make_classifier
from .models import make_regressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from .provenance import collect_provenance
from .split import split_dataset
from .train import _canonical_hash, create_stratified_folds, create_regression_folds, run_dummy_cross_validation
from .tuning import optimize, optimize_regression


@dataclass(frozen=True)
class RunConfig:
    validation: AppConfig = field(default_factory=AppConfig)
    candidates: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")
    tune: bool = False
    tuning_trials: int = 3
    budget_seconds: float = 600.0
    max_feature_cardinality: int = 1000
    task_type: str = "classification"

    def __post_init__(self):
        if not isinstance(self.validation, AppConfig) or type(self.tune) is not bool or type(self.tuning_trials) is not int or type(self.max_feature_cardinality) is not int or isinstance(self.budget_seconds, bool) or not isinstance(self.budget_seconds, (int, float)):
            raise ValueError("Invalid run configuration types")
        if self.task_type not in {"classification", "regression"}:
            raise ValueError("Unsupported task type")
        allowed = {"logistic_regression", "random_forest", "xgboost"} if self.task_type == "classification" else {"ridge", "random_forest", "xgboost"}
        if not self.candidates or len(set(self.candidates)) != len(self.candidates) or not set(self.candidates) <= allowed:
            raise ValueError("Candidates must be a nonempty unique list of supported classifiers")
        if not math.isfinite(self.budget_seconds) or self.budget_seconds <= 0 or not 1 <= self.tuning_trials <= 15 or self.max_feature_cardinality < 2:
            raise ValueError("Invalid training budget, trial count or feature cardinality limit")
        if self.validation.random_seed != 42 or self.validation.cv_folds != 5:
            raise ValueError("Current candidate factories require seed 42 and five folds")


def _run_automl(source, *, target_column: str, excluded_columns: tuple[str, ...] = (), positive_class=None, config: RunConfig = RunConfig(), run_root: Path, model_root: Path, explain_for_tracking: bool = False) -> dict:
    """Execute one local run. Deadline is soft and does not interrupt an active fit.

    Duplicate feature groups unsupported by ordinary stratified CV are rejected
    before fitting; no holdout metric participates in selection.
    """
    run_id = "run-" + uuid.uuid4().hex
    directory = Path(run_root) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    report = {"run_id": run_id, "status": "validating", "config": asdict(config), "target_column": target_column, "excluded_columns": list(excluded_columns)}
    def save():
        (directory / "run.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False), encoding="utf-8")
    save()
    try:
        dataset = load_and_validate_csv(source, target_column=target_column, excluded_columns=excluded_columns, config=config.validation, task_type=config.task_type)
        if config.task_type == "regression":
            return _run_regression(dataset, target_column, config, directory, model_root, report, save, explain_for_tracking)
        labels = dataset.target.unique().tolist()
        if positive_class not in labels:
            raise ValidationError("Positive class must be one of the two target labels")
        negative = next(label for label in labels if label != positive_class)
        if str(negative) == str(positive_class):
            raise ValidationError("Class labels must have distinct string representations")
        mapping = {str(negative): 0, str(positive_class): 1}
        split = split_dataset(dataset, config.validation)
        columns = list(dataset.feature_columns)
        development = split.development.loc[:, columns + [target_column]].reset_index(drop=True)
        X = development[columns]
        for column in columns:
            if not np.issubdtype(X[column].dtype, np.number) and X[column].nunique(dropna=True) > config.max_feature_cardinality:
                raise ValidationError(f"Feature {column!r} exceeds cardinality limit")
        folds = create_stratified_folds(development, target_column=target_column, row_ids=split.manifest["development_row_ids"], config=config.validation)
        (directory / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
        (directory / "split.json").write_text(json.dumps(split.manifest, indent=2), encoding="utf-8")
        report.update(status="training", dataset_hash=dataset.dataset_hash, split_hash=split.manifest["split_hash"], cv_fold_hash=folds["cv_fold_hash"], config_hash=_canonical_hash(asdict(config)), provenance=collect_provenance())
        save()
        baseline = run_dummy_cross_validation(development, target_column=target_column, fold_manifest=folds)
        y = development[target_column].map(lambda value: mapping[str(value)]).to_numpy()
        deadline = time.monotonic() + config.budget_seconds
        candidates = {}
        with threadpool_limits(limits=2):
            for name in config.candidates:
                metrics, durations = [], []
                try:
                    for fold in folds["folds"]:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Soft training budget expired between fits")
                        tr, va = fold["train_indices"], fold["validation_indices"]
                        pipeline = make_estimator_pipeline(X.iloc[tr], make_classifier(name, DEFAULT_PARAMETERS[name]))
                        start = time.monotonic(); pipeline.fit(X.iloc[tr], y[tr]); durations.append(time.monotonic() - start)
                        metrics.append(classification_metrics(y[va], pipeline.predict(X.iloc[va])))
                    candidates[name] = {"status": "completed", "parameters": DEFAULT_PARAMETERS[name], "metrics": summarize_fold_metrics(metrics), "fit_seconds": durations}
                except Exception as error:
                    candidates[name] = {"status": "failed", "error": f"{type(error).__name__}: {error}", "fit_seconds": durations}
            report["candidates"] = candidates
            report["baseline"] = baseline
            save()
            valid = [(name, value) for name, value in candidates.items() if value["status"] == "completed"]
            if not valid:
                raise ValidationError("No candidate completed all development folds")
            valid.sort(key=lambda item: (-item[1]["metrics"]["macro_f1"]["mean"], sum(item[1]["fit_seconds"])/len(item[1]["fit_seconds"]), item[0]))
            winner, original = valid[0]
            chosen = dict(original["parameters"])
            tuning = None
            remaining = deadline - time.monotonic()
            if config.tune and remaining > 0:
                study, elapsed = optimize(X, y, folds["folds"], winner, n_trials=config.tuning_trials, timeout=remaining)
                trials = [{"number": t.number, "status": t.state.name, "value": t.value, "parameters": t.params, "folds": t.user_attrs.get("folds", []), "error": t.user_attrs.get("error")} for t in study.trials]
                complete = [t for t in study.trials if t.state.name == "COMPLETE" and t.value is not None and math.isfinite(t.value)]
                if complete and max(complete, key=lambda t: t.value).value > original["metrics"]["macro_f1"]["mean"]:
                    chosen = max(complete, key=lambda t: t.value).params
                tuning = {"trials": trials, "elapsed_seconds": elapsed, "default_retained": chosen == original["parameters"]}
            if time.monotonic() >= deadline:
                raise TimeoutError("Soft training budget expired before development refit")
            frozen = {"dataset_hash": dataset.dataset_hash, "split_hash": split.manifest["split_hash"], "cv_fold_hash": folds["cv_fold_hash"], "algorithm": winner, "hyperparameters": chosen, "label_mapping": mapping, "positive_class": str(positive_class)}
            frozen_hash = _canonical_hash(frozen)
            report.update(status="frozen", baseline=baseline, candidates=candidates, selected=winner, tuning=tuning, frozen=frozen, frozen_hash=frozen_hash)
            save()
            pipeline = make_estimator_pipeline(X, make_classifier(winner, chosen))
            pipeline.fit(X, y)
            if explain_for_tracking:
                report["explainability"] = _explanation_summary(pipeline, X, "classification", mapping, str(positive_class))
            checkpoint = directory / "checkpoint.joblib"
            original_labels = [value.item() if isinstance(value, np.generic) else value for value in (negative, positive_class)]
            joblib.dump({"pipeline": pipeline, "schema": infer_feature_schema(X), "label_mapping": mapping, "original_labels": original_labels, "frozen": frozen, "frozen_hash": frozen_hash}, checkpoint)
            checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            # The sole final holdout evaluation follows the persisted freeze.
            holdout_x = split.holdout.loc[:, columns]
            holdout_y = split.holdout[target_column].map(lambda value: mapping[str(value)]).to_numpy()
            probability, _ = probability_for_positive(pipeline, holdout_x)
            evaluation = evaluate_binary(holdout_y, pipeline.predict(holdout_x), probability)
            frozen_report = {"checkpoint_sha256": checkpoint_hash, "frozen_hash": frozen_hash, "frozen": frozen, "evaluation": evaluation}
            report_path = directory / "evaluation.json"
            report_path.write_text(json.dumps(frozen_report, indent=2, allow_nan=False), encoding="utf-8")
            publish_bundle(Path(model_root), run_id, checkpoint, report_path, {"config_hash": report["config_hash"], **report["provenance"]})
        report.update(status="completed", model_id=run_id, evaluation=evaluation)
        save()
        return report
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


def load_run_model(model_root: Path, model_id: str) -> dict:
    """Load a bundle only from an administrator-controlled trusted model root."""
    return load_bundle(Path(model_root), model_id)


def _run_regression(dataset, target_column, config, directory, model_root, report, save, explain_for_tracking=False):
    """Execute regression within the same run lifecycle, preserving its freeze boundary."""
    split = split_dataset(dataset, config.validation)
    columns = list(dataset.feature_columns)
    development = split.development.loc[:, columns + [target_column]].reset_index(drop=True)
    X = development[columns]
    for column in columns:
        if not np.issubdtype(X[column].dtype, np.number) and X[column].nunique(dropna=True) > config.max_feature_cardinality:
            raise ValidationError(f"Feature {column!r} exceeds cardinality limit")
    folds = create_regression_folds(development, target_column=target_column, row_ids=split.manifest["development_row_ids"], config=config.validation)
    (directory / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    (directory / "split.json").write_text(json.dumps(split.manifest, indent=2), encoding="utf-8")
    y = development[target_column].to_numpy(dtype=float)
    report.update(status="training", dataset_hash=dataset.dataset_hash, split_hash=split.manifest["split_hash"], cv_fold_hash=folds["cv_fold_hash"], config_hash=_canonical_hash(asdict(config)), provenance=collect_provenance())
    save()
    deadline = time.monotonic() + config.budget_seconds
    defaults = {"dummy": {}, "ridge": {"alpha": 1.0}, "random_forest": {"n_estimators": 100, "max_depth": 15}, "xgboost": {"n_estimators": 100, "max_depth": 5, "learning_rate": .1}}
    def metrics(actual, predicted):
        return {"rmse": float(root_mean_squared_error(actual, predicted)), "mae": float(mean_absolute_error(actual, predicted)), "r2": float(r2_score(actual, predicted))}
    candidates = {}
    with threadpool_limits(limits=2):
        for name in ("dummy",) + config.candidates:
            rows, durations = [], []
            try:
                for fold in folds["folds"]:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Soft training budget expired between fits")
                    tr, va = fold["train_indices"], fold["validation_indices"]
                    pipe = make_estimator_pipeline(X.iloc[tr], make_regressor(name, defaults[name]))
                    started = time.monotonic(); pipe.fit(X.iloc[tr], y[tr]); durations.append(time.monotonic() - started)
                    rows.append(metrics(y[va], pipe.predict(X.iloc[va])))
                summary = {k: {"mean": float(np.mean([row[k] for row in rows])), "std": float(np.std([row[k] for row in rows]))} for k in ("rmse", "mae", "r2")}
                candidates[name] = {"status": "completed", "parameters": defaults[name], "metrics": summary, "fold_metrics": rows, "fit_seconds": durations}
            except Exception as error:
                candidates[name] = {"status": "failed", "error": f"{type(error).__name__}: {error}", "fit_seconds": durations}
        report["candidates"] = candidates; save()
        valid = [(name, item) for name, item in candidates.items() if name != "dummy" and item["status"] == "completed" and math.isfinite(item["metrics"]["rmse"]["mean"])]
        if not valid:
            raise ValidationError("No regression candidate completed all folds")
        valid.sort(key=lambda pair: (pair[1]["metrics"]["rmse"]["mean"], sum(pair[1]["fit_seconds"]) / len(pair[1]["fit_seconds"]), pair[0]))
        winner, original = valid[0]; chosen = dict(original["parameters"]); tuning = None
        remaining = deadline - time.monotonic()
        if config.tune and remaining > 0:
            study, elapsed = optimize_regression(X, y, folds["folds"], winner, n_trials=config.tuning_trials, timeout=remaining)
            completed = [t for t in study.trials if t.state.name == "COMPLETE" and t.value is not None and math.isfinite(t.value)]
            if completed and min(completed, key=lambda t: t.value).value < original["metrics"]["rmse"]["mean"]:
                chosen = min(completed, key=lambda t: t.value).params
            tuning = {"elapsed_seconds": elapsed, "default_retained": chosen == original["parameters"], "trials": [{"number": t.number, "status": t.state.name, "value": t.value, "parameters": t.params, "folds": t.user_attrs.get("folds", [])} for t in study.trials]}
        if time.monotonic() >= deadline:
            raise TimeoutError("Soft training budget expired before regression refit")
        frozen = {"task_type": "regression", "dataset_hash": dataset.dataset_hash, "split_hash": split.manifest["split_hash"], "cv_fold_hash": folds["cv_fold_hash"], "algorithm": winner, "hyperparameters": chosen}
        frozen_hash = _canonical_hash(frozen)
        report.update(status="frozen", selected=winner, tuning=tuning, frozen=frozen, frozen_hash=frozen_hash); save()
        pipeline = make_estimator_pipeline(X, make_regressor(winner, chosen)); pipeline.fit(X, y)
        if explain_for_tracking:
            report["explainability"] = _explanation_summary(pipeline, X, "regression")
        checkpoint = directory / "checkpoint.joblib"
        joblib.dump({"pipeline": pipeline, "schema": infer_feature_schema(X), "task_type": "regression", "frozen": frozen, "frozen_hash": frozen_hash}, checkpoint)
        actual = split.holdout[target_column].to_numpy(dtype=float)
        predicted = pipeline.predict(split.holdout.loc[:, columns])
        evaluation = metrics(actual, predicted)
        residuals = actual - predicted
        evaluation["residual_mean"] = float(np.mean(residuals))
        evaluation["residual_std"] = float(np.std(residuals))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(7, 7), layout="constrained")
        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())
        axes[0].plot([low, high], [low, high], linestyle="--", color="#64788d", label="Exact prediction")
        axes[0].scatter(actual, predicted, s=18, alpha=.6, color="#087f78", edgecolors="none")
        axes[0].set(xlabel="Actual value", ylabel="Predicted value", title="Actual vs. predicted")
        axes[0].legend(frameon=False)
        axes[1].scatter(predicted, residuals, s=18, alpha=.6, color="#087f78", edgecolors="none")
        axes[1].axhline(0, linestyle="--", color="#64788d")
        extent = np.max(np.abs(residuals))
        if extent > 0:
            axes[1].set_ylim(-1.05 * extent, 1.05 * extent)
        axes[1].set(xlabel="Predicted value", ylabel="Actual − predicted", title="Residuals vs. predicted")
        for axis in axes:
            axis.grid(alpha=.2)
            axis.set_axisbelow(True)
        fig.savefig(directory / "regression_diagnostics.png", dpi=150)
        plt.close(fig)
        frozen_report = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "frozen_hash": frozen_hash, "frozen": frozen, "evaluation": evaluation}
        report_path = directory / "evaluation.json"; report_path.write_text(json.dumps(frozen_report, indent=2, allow_nan=False), encoding="utf-8")
        publish_bundle(Path(model_root), report["run_id"], checkpoint, report_path, {"config_hash": report["config_hash"], **report["provenance"]})
    report.update(status="completed", model_id=report["run_id"], evaluation=evaluation); save()
    return report


def _explanation_summary(pipeline, features, task_type, mapping=None, positive_class=None):
    """Summarize bounded development-only SHAP without retaining input rows."""
    started = time.perf_counter()
    try:
        from .explain import explain, feature_mapping
        names, _ = feature_mapping(pipeline.named_steps["preprocess"])
        if len(names) > 5000:
            return {"status": "skipped", "reason": "transformed_feature_limit"}
        schema = infer_feature_schema(features)
        contract = {"feature_names": schema.feature_names, "feature_kinds": schema.feature_kinds, "task_type": task_type}
        if task_type == "classification":
            contract.update(label_mapping=mapping, positive_class=positive_class)
        background = features.sample(n=min(32, len(features)), random_state=42)
        samples = features.sample(n=min(16, len(features)), random_state=43)
        result = explain({"pipeline": pipeline, "schema": contract}, background, samples)
        return {"status": "completed", "sample_count": len(samples), "background_count": len(background), "computation_seconds": time.perf_counter() - started, "max_additivity_error": result["max_additivity_error"], "output_space": result["output_space"]}
    except Exception as error:
        return {"status": "failed", "error_type": type(error).__name__}


def run_automl(source, *, target_column: str, excluded_columns: tuple[str, ...] = (), positive_class=None, config: RunConfig = RunConfig(), run_root: Path, model_root: Path, tracker=None, on_tracking_start=None) -> dict:
    """Run AutoML and, when configured, track and register the evaluated bundle.

    Tracking failures propagate to callers; an already-published bundle may need
    administrative reconciliation and is never silently marked registered.
    """
    if tracker is None:
        return _run_automl(source, target_column=target_column, excluded_columns=excluded_columns, positive_class=positive_class, config=config, run_root=run_root, model_root=model_root)
    run_id = tracker.start(config.task_type)
    try:
        if on_tracking_start is not None:
            on_tracking_start(run_id)
        report = _run_automl(source, target_column=target_column, excluded_columns=excluded_columns, positive_class=positive_class, config=config, run_root=run_root, model_root=model_root, explain_for_tracking=True)
        report["tracking"] = tracker.complete(run_id, report, Path(model_root))
        (Path(run_root) / report["run_id"] / "run.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False), encoding="utf-8")
        return report
    except Exception:
        try:
            tracker.fail(run_id)
        except Exception:
            pass
        raise
