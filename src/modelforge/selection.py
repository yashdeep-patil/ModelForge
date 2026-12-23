"""Provisional development-CV ranking and in-memory refitting."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.preprocessing import LabelEncoder

from .preprocess import FeatureSchema, infer_feature_schema, make_estimator_pipeline


def rank_candidates(baseline: dict, experiments: dict) -> dict:
    """Compare only completed, finite five-fold results with matching provenance."""
    for key in ("dataset_hash", "split_hash", "cv_fold_hash"):
        if not baseline.get(key) or baseline[key] != experiments.get(key):
            raise ValueError(f"Mismatched {key}")
    base = float(baseline["baseline"]["metrics"]["macro_f1"]["mean"])
    if not math.isfinite(base):
        raise ValueError("Baseline macro-F1 must be finite")
    rows, excluded = [], {}
    for name, result in experiments["candidates"].items():
        try:
            folds = result["folds"]
            if result["status"] != "completed" or len(folds) != 5 or len({f["fold"] for f in folds}) != 5:
                raise ValueError("incomplete or failed")
            metrics = result["metrics"]
            values = [float(metrics[m][k]) for m in ("macro_f1", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall") for k in ("mean", "std")]
            times = [float(f["fit_seconds"]) for f in folds]
            if not all(math.isfinite(v) for v in values + times) or any(t < 0 for t in times):
                raise ValueError("non-finite metrics or invalid time")
            rows.append({"algorithm": name, "parameters": result.get("parameters"), "metrics": metrics, "mean_fit_seconds": sum(times)/len(times), "total_fit_seconds": sum(times), "improvement_over_baseline": metrics["macro_f1"]["mean"] - base})
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            excluded[name] = str(exc)
    rows.sort(key=lambda r: (-r["metrics"]["macro_f1"]["mean"], r["mean_fit_seconds"], r["algorithm"]))
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    return {"provisional": True, "baseline_macro_f1": base, "leaderboard": rows, "excluded": excluded, "no_candidate_outperforms_baseline": not rows or rows[0]["improvement_over_baseline"] <= 0, "selected": rows[0]["algorithm"] if rows else None, "dataset_hash": baseline["dataset_hash"], "split_hash": baseline["split_hash"], "cv_fold_hash": baseline["cv_fold_hash"]}


@dataclass
class RefitResult:
    pipeline: Any
    schema: FeatureSchema
    class_order: tuple[Any, ...]
    model_configuration: dict


def refit_development(features: pd.DataFrame, target: pd.Series, estimator: BaseEstimator) -> RefitResult:
    """Fit a selected pipeline in memory on explicitly supplied development rows."""
    if len(features) != len(target) or not features.index.equals(target.index):
        raise ValueError("Development features and targets must have matching indices")
    encoder = LabelEncoder().fit(target)
    schema = infer_feature_schema(features)
    pipeline = make_estimator_pipeline(features, estimator)
    pipeline.fit(features, encoder.transform(target))
    return RefitResult(pipeline, schema, tuple(encoder.classes_.tolist()), estimator.get_params(deep=False))
