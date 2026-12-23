"""Freeze and evaluate each tuned winner exactly once on its reserved holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits

from modelforge.data import load_and_validate_csv
from modelforge.final_evaluation import evaluate_binary, prediction_latency, probability_for_positive, subgroup_errors
from modelforge.preprocess import infer_feature_schema, make_estimator_pipeline
from modelforge.split import split_dataset
from modelforge.train import _canonical_hash
from modelforge.tuning import estimator
from run_tuning import ROOT, SPECS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(name, *, reproduce_reason=None):
    path, baseline_name, _ = SPECS[name]
    positive = {"adult": ">50K", "wdbc": "M"}[name]
    tuning_path = ROOT / "reports/tuning" / f"{name}.json"
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    baseline_path = ROOT / "reports/baseline" / baseline_name
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    folds = json.loads((baseline_path.parent / baseline["fold_manifest"]).read_text(encoding="utf-8"))
    fold_hash = folds.pop("cv_fold_hash")
    if _canonical_hash(tuning["configuration"]) != tuning["configuration_hash"] or _canonical_hash(folds) != fold_hash:
        raise ValueError("Tuning configuration or fold hash mismatch")
    dataset = load_and_validate_csv(ROOT / path, target_column="target")
    split = split_dataset(dataset)
    hashes = {"dataset_hash": dataset.dataset_hash, "split_hash": split.manifest["split_hash"], "cv_fold_hash": fold_hash}
    if any(tuning.get(k) != v or baseline.get(k) != v for k, v in hashes.items()) or folds["development_row_ids"] != split.manifest["development_row_ids"]:
        raise ValueError("Dataset, split, or fold provenance mismatch")
    selected = tuning["selected"]
    matches = [t for t in tuning["trials"] if t["status"] == "COMPLETE" and t["parameters"] == selected["parameters"] and t["value"] == selected["cv_macro_f1"]]
    if not matches or selected["algorithm"] != tuning["configuration"]["algorithm"]:
        raise ValueError("Selected configuration does not match a completed tuning trial")
    labels = tuning["label_mapping"]
    if len(labels) != 2 or positive not in labels:
        raise ValueError("Invalid tuning labels or positive class")
    negative = next(label for label in labels if label != positive)
    mapping = {negative: 0, positive: 1}
    model = estimator(selected["algorithm"], selected["parameters"])
    frozen = {"dataset": name, **hashes, "tuning_configuration_hash": tuning["configuration_hash"], "tuning_report_sha256": digest(tuning_path), "algorithm": selected["algorithm"], "hyperparameters": selected["parameters"], "estimator_parameters": {k: (str(v) if isinstance(v, float) and not np.isfinite(v) else v) for k, v in model.get_params(deep=False).items()}, "label_mapping": mapping, "positive_class": positive}
    frozen_hash = _canonical_hash(frozen)
    report_dir = ROOT / "reports/evaluation"
    checkpoint_dir = ROOT / "artifacts/evaluation"
    report_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = frozen_hash[:16]
    if reproduce_reason is not None:
        if not reproduce_reason.strip():
            raise ValueError("A nonempty reproduction reason is required")
        suffix += "-reproduction-" + str(time.time_ns())
    report_path = report_dir / f"{name}-{suffix}.json"
    reservation = report_dir / f"{name}-{suffix}.frozen.json"
    if report_path.exists() and reproduce_reason is None:
        print(f"{name}: reusing {report_path}", flush=True)
        return
    try:
        with reservation.open("x", encoding="utf-8") as stream:
            json.dump({"frozen": frozen, "frozen_hash": frozen_hash, "reproduction_reason": reproduce_reason}, stream, indent=2)
    except FileExistsError as exc:
        raise RuntimeError("A previous evaluation was reserved but has no report; inspect it before an explicit reproduction") from exc
    development = split.development
    X = development.drop(columns=["target"])
    y = development["target"].map(mapping).to_numpy()
    schema = infer_feature_schema(X)
    with threadpool_limits(limits=2):
        pipeline = make_estimator_pipeline(X, model)
        start = time.perf_counter(); pipeline.fit(X, y); training_seconds = time.perf_counter() - start
        dummy = DummyClassifier(strategy="most_frequent")
        placeholder = np.ones((len(y), 1))
        start = time.perf_counter(); dummy.fit(placeholder, y); dummy_training_seconds = time.perf_counter() - start
        checkpoint = checkpoint_dir / f"{name}-{suffix}.joblib"
        joblib.dump({"pipeline": pipeline, "schema": schema, "label_mapping": mapping, "frozen": frozen, "frozen_hash": frozen_hash}, checkpoint)
        checkpoint_hash = digest(checkpoint)
        # Holdout is first accessed only after configuration and fitted checkpoint are frozen.
        holdout = split.holdout
        test_x = holdout.drop(columns=["target"])
        test_y = holdout["target"].map(mapping).to_numpy()
        probabilities, classes = probability_for_positive(pipeline, test_x)
        predictions = pipeline.predict(test_x)
        winner = evaluate_binary(test_y, predictions, probabilities)
        base_x = np.ones((len(test_y), 1))
        base_classes = list(dummy.classes_)
        base_probability = dummy.predict_proba(base_x)[:, base_classes.index(1)]
        base = evaluate_binary(test_y, dummy.predict(base_x), base_probability)
        latency = prediction_latency(pipeline, test_x)
    subgroup = subgroup_errors(test_x, test_y, predictions) if name == "adult" else None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(winner["confusion_matrix"], cmap="Blues"); axes[0].set_title("Winner confusion matrix (negative, positive)")
    curve = winner["calibration_curve"]; axes[1].plot(curve["mean_predicted_probability"], curve["fraction_positive"], marker="o"); axes[1].plot([0, 1], [0, 1], "--"); axes[1].set_title("Holdout calibration")
    fig.tight_layout(); plot = report_dir / f"{name}-{suffix}.png"; fig.savefig(plot); plt.close(fig)
    report = {"frozen": frozen, "frozen_hash": frozen_hash, "reproduction_reason": reproduce_reason, "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": checkpoint_hash, "pipeline_size_bytes": checkpoint.stat().st_size, "feature_schema": {"feature_names": list(schema.feature_names), "feature_kinds": list(schema.feature_kinds)}, "probability_classes": classes, "holdout_rows": len(holdout), "winner": winner, "baseline": base, "training_seconds": training_seconds, "baseline_training_seconds": dummy_training_seconds, "prediction_latency": latency, "subgroups": subgroup, "plot": str(plot.relative_to(ROOT)), "limitations": ["One holdout evaluation; results are not used to select or tune the model.", "Subgroup error rates are descriptive, unadjusted and suppressed below 30 records; they do not establish fairness or causality.", "Calibration bins with no samples are omitted."]}
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
    print(f"{name}: {report_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduce-reason", help="Explicitly document why a repeat holdout evaluation is required")
    args = parser.parse_args()
    for dataset in ("adult", "wdbc"):
        run(dataset, reproduce_reason=args.reproduce_reason)
