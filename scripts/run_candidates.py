"""Run candidate classifiers on the persisted development-only CV folds."""
from __future__ import annotations

import json
import time
import subprocess
import platform
import importlib.metadata
import hashlib
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from modelforge.config import AppConfig
from modelforge.data import load_and_validate_csv
from modelforge.evaluate import classification_metrics, summarize_fold_metrics
from modelforge.preprocess import make_estimator_pipeline
from modelforge.split import split_dataset, _feature_groups
from modelforge.train import _canonical_hash

ROOT = Path(__file__).resolve().parents[1]
DEADLINE_SECONDS = 600


def json_value(value):
    """Represent non-finite and type-valued estimator options unambiguously."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"__float__": str(value)}
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    return value


def provenance() -> dict:
    """Capture environment and source state; unavailable Git is explicit."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost-cpu", "threadpoolctl", "PyYAML")}
    versions["python"] = platform.python_version()
    sources = ("src/modelforge/preprocess.py", "src/modelforge/data.py", "src/modelforge/split.py", "scripts/run_candidates.py", "configs/default.yaml")
    return {"git_commit": commit, "git_dirty": dirty, "dependency_versions": versions,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}


def fit_candidates(X, encoded, folds, models, *, deadline_seconds=DEADLINE_SECONDS, clock=None):
    """Fit development folds, checking the shared soft deadline before each fit."""
    clock = clock or time.monotonic
    started = clock()
    results = {}
    with threadpool_limits(limits=2):
        for name, estimator in models.items():
            result = {"status": "completed", "parameters": estimator.get_params(deep=False), "folds": []}
            try:
                for fold in folds:
                    if clock() - started >= deadline_seconds:
                        result["status"] = "deadline_exceeded"
                        break
                    train, valid = fold["train_indices"], fold["validation_indices"]
                    model = make_estimator_pipeline(X.iloc[train], estimator)
                    t0 = clock()
                    model.fit(X.iloc[train], encoded[train])
                    fit_time = clock() - t0
                    preprocessor = model.named_steps["preprocess"]
                    preprocessing = {"parameters": preprocessor.get_params(deep=False), "steps": {}}
                    for step_name, transformer, columns in preprocessor.transformers:
                        preprocessing["steps"][step_name] = {"columns": columns, "steps": [{"name": key, "class": type(step).__name__, "parameters": {k: (v.__name__ if callable(v) else v) for k, v in step.get_params(deep=False).items()}} for key, step in transformer.steps]}
                    # The estimator list is represented by the separate steps above.
                    preprocessing["parameters"].pop("transformers", None)
                    result["folds"].append({"fold": fold["fold"], "fit_seconds": fit_time, "preprocessing": preprocessing, "metrics": classification_metrics(encoded[valid], model.predict(X.iloc[valid]))})
                if result["status"] == "completed":
                    result["metrics"] = summarize_fold_metrics([item["metrics"] for item in result["folds"]])
            except Exception as exc:
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
            results[name] = result
    return results, clock() - started


def run(dataset_path: Path, baseline_path: Path, output_path: Path) -> dict:
    """Validate provenance and run each candidate on the persisted folds."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    dataset = load_and_validate_csv(dataset_path, target_column="target")
    split = split_dataset(dataset)
    if dataset.dataset_hash != baseline["dataset_hash"] or split.manifest["split_hash"] != baseline["split_hash"]:
        raise ValueError("Dataset or split hash does not match baseline report")
    folds = json.loads((baseline_path.parent / baseline["fold_manifest"]).read_text(encoding="utf-8"))
    digest = folds.pop("cv_fold_hash")
    if _canonical_hash(folds) != digest or digest != baseline["cv_fold_hash"]:
        raise ValueError("CV fold hash does not match baseline report")
    if folds["development_row_ids"] != split.manifest["development_row_ids"] or len(folds["folds"]) != 5:
        raise ValueError("CV folds do not match the development split")
    dev = split.development.reset_index(drop=True)
    X = dev.drop(columns=["target"])
    y = dev["target"]
    groups = _feature_groups(X)
    expected = set(range(len(dev)))
    for fold in folds["folds"]:
        train, valid = fold["train_indices"], fold["validation_indices"]
        if set(train) & set(valid) or set(train) | set(valid) != expected or set(groups.iloc[train]) & set(groups.iloc[valid]):
            raise ValueError("Invalid or leaking fold definition")
    labels = LabelEncoder().fit(y)
    encoded = labels.transform(y)
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=2),
        "xgboost": XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=2, tree_method="hist", device="cpu"),
    }
    config = asdict(AppConfig())
    report = {"dataset_hash": dataset.dataset_hash, "split_hash": split.manifest["split_hash"], "cv_fold_hash": digest, "label_mapping": [str(x) for x in labels.classes_], "deadline_seconds": DEADLINE_SECONDS, "configuration": config, "configuration_hash": _canonical_hash(config), "provenance": provenance()}
    report["candidates"], report["elapsed_seconds"] = fit_candidates(X, encoded, folds["folds"], models)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(json_value(report), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    for name, path, baseline in [("adult", "data/processed/adult_demo_clean.csv", "adult_demo_16bfe613109e_13697ec5abaa.baseline.json"), ("wdbc", "data/raw/wdbc.csv", "wdbc_f0c6e9cfd653_522968664eaa.baseline.json")]:
        report = run(ROOT / path, ROOT / "reports/baseline" / baseline, ROOT / "reports/candidates" / f"{name}.json")
        print(name, json.dumps(report["candidates"], sort_keys=True), flush=True)
