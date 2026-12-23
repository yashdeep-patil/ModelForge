"""Run seeded tuning on stored development folds; never score holdout."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import optuna
from sklearn.preprocessing import LabelEncoder

from modelforge.data import load_and_validate_csv
from modelforge.split import split_dataset, _feature_groups
from modelforge.train import _canonical_hash
from modelforge.tuning import optimize
try:
    from scripts.run_candidates import provenance
except ModuleNotFoundError:
    from run_candidates import provenance

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "adult": ("data/processed/adult_demo_clean.csv", "adult_demo_16bfe613109e_13697ec5abaa.baseline.json", "xgboost"),
    "wdbc": ("data/raw/wdbc.csv", "wdbc_f0c6e9cfd653_522968664eaa.baseline.json", "logistic_regression"),
}
SEARCH_SPACE = {
    "logistic_regression": {"C": [0.001, 100, "log"], "class_weight": [None, "balanced"]},
    "random_forest": {"n_estimators": [50, 200], "max_depth": [5, 20], "min_samples_split": [2, 20], "min_samples_leaf": [1, 10], "max_features": ["sqrt", "log2"], "class_weight": [None, "balanced"]},
    "xgboost": {"n_estimators": [50, 200], "max_depth": [3, 7], "learning_rate": [0.01, 0.3, "log"], "subsample": [0.6, 1.0], "colsample_bytree": [0.6, 1.0], "reg_lambda": [0.001, 10, "log"]},
}


def choose_default_or_tuned(selection, algorithm, study):
    original = selection["leaderboard"][0]
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    best = max(completed, key=lambda t: t.value) if completed else None
    if best is not None and best.value > original["metrics"]["macro_f1"]["mean"]:
        return {"algorithm": algorithm, "parameters": best.params, "cv_macro_f1": best.value, "reason": "Tuned trial exceeds best original leaderboard score"}
    return {"algorithm": original["algorithm"], "parameters": original["parameters"], "cv_macro_f1": original["metrics"]["macro_f1"]["mean"], "reason": "Original leaderboard winner retained; no tuned trial exceeded its score"}


def run(name, trials, timeout):
    path, baseline_name, algorithm = SPECS[name]
    baseline_path = ROOT / "reports/baseline" / baseline_name
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "reports/selection" / f"{name}.json").read_text(encoding="utf-8"))
    dataset = load_and_validate_csv(ROOT / path, target_column="target")
    split = split_dataset(dataset)
    manifest = json.loads((baseline_path.parent / baseline["fold_manifest"]).read_text(encoding="utf-8"))
    digest = manifest.pop("cv_fold_hash")
    if dataset.dataset_hash != baseline["dataset_hash"] or split.manifest["split_hash"] != baseline["split_hash"] or _canonical_hash(manifest) != digest or digest != baseline["cv_fold_hash"] or manifest["development_row_ids"] != split.manifest["development_row_ids"] or any(selection[k] != baseline[k] for k in ("dataset_hash", "split_hash", "cv_fold_hash")):
        raise ValueError("Dataset, split, fold, or selection provenance mismatch")
    development = split.development.reset_index(drop=True)
    features = development.drop(columns=["target"])
    groups = _feature_groups(features)
    expected = set(range(len(features)))
    for fold in manifest["folds"]:
        train, valid = fold["train_indices"], fold["validation_indices"]
        if set(train) & set(valid) or set(train) | set(valid) != expected or set(groups.iloc[train]) & set(groups.iloc[valid]):
            raise ValueError("Invalid or leaking CV fold")
    encoder = LabelEncoder().fit(development["target"])
    target = encoder.transform(development["target"])
    study, elapsed = optimize(features, target, manifest["folds"], algorithm, n_trials=trials, timeout=timeout)
    config = {"algorithm": algorithm, "n_trials": trials, "timeout_seconds": timeout, "seed": 42, "sampler": "TPESampler", "parallel_trials": 1, "model_threads": 2, "search_space": SEARCH_SPACE[algorithm]}
    info = provenance()
    info["dependency_versions"]["optuna"] = importlib.metadata.version("optuna")
    for source in ("src/modelforge/tuning.py", "scripts/run_tuning.py", "requirements.in"):
        info["source_sha256"][source] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    original = next(item for item in selection["leaderboard"] if item["algorithm"] == algorithm)
    report = {"dataset": name, "dataset_hash": dataset.dataset_hash, "split_hash": split.manifest["split_hash"], "cv_fold_hash": digest, "configuration": config, "configuration_hash": _canonical_hash(config), "label_mapping": encoder.classes_.tolist(), "provenance": info, "elapsed_seconds": elapsed, "deadline_policy": "Soft deadline checked between fits; a running fit cannot be interrupted.", "original_candidate": original, "original_leaderboard": selection["leaderboard"], "trials": [{"number": t.number, "status": t.state.name, "parameters": t.params, "value": t.value, "folds": t.user_attrs.get("folds", []), "error": t.user_attrs.get("error"), "reason": t.user_attrs.get("reason"), "duration_seconds": t.duration.total_seconds() if t.duration else None} for t in study.trials], "selected": choose_default_or_tuned(selection, algorithm, study), "interpretation": "Development CV scores, not unbiased generalization estimates."}
    output = ROOT / "reports/tuning" / f"{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(name, report["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if not 1 <= args.trials <= 15:
        parser.error("trials must be between 1 and 15")
    for dataset in SPECS:
        run(dataset, args.trials, args.timeout)
