"""Metrics for a frozen binary holdout evaluation; never used for selection."""
from __future__ import annotations

import time
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score)


def evaluate_binary(y, predictions, positive_probabilities, *, n_bins=10):
    """Evaluate encoded binary labels, where one is the documented positive class."""
    y, predictions, p = np.asarray(y), np.asarray(predictions), np.asarray(positive_probabilities)
    if y.ndim != 1 or predictions.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) != len(predictions) or set(np.unique(y)) != {0, 1} or not set(np.unique(predictions)) <= {0, 1} or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Holdout requires aligned binary labels and predictions and finite probabilities in [0, 1]")
    fraction, mean = calibration_curve(y, p, n_bins=n_bins, strategy="uniform")
    return {"accuracy": float(accuracy_score(y, predictions)), "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
            "macro_precision": float(precision_score(y, predictions, average="macro", zero_division=0)), "macro_recall": float(recall_score(y, predictions, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)), "per_class": classification_report(y, predictions, labels=[0, 1], output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(), "roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)), "brier_score": float(brier_score_loss(y, p)),
            "calibration_curve": {"mean_predicted_probability": mean.tolist(), "fraction_positive": fraction.tolist(), "n_bins": n_bins}}


def probability_for_positive(pipeline, X):
    """Resolve probability column from fitted estimator classes, never assume order."""
    classes = np.asarray(pipeline.classes_)
    positions = np.flatnonzero(classes == 1)
    if len(positions) != 1 or len(classes) != 2:
        raise ValueError("Fitted estimator must expose a unique encoded positive class 1")
    return pipeline.predict_proba(X)[:, int(positions[0])], classes.tolist()


def subgroup_errors(frame, y, predicted, *, min_samples=30):
    """Descriptive error rates, suppressing small groups; not a fairness audit."""
    result = {}
    for column in ("sex", "race"):
        if column not in frame:
            raise ValueError(f"Missing subgroup column {column}")
        groups = frame[column].fillna("<missing>").astype(str).reset_index(drop=True)
        result[column] = {}
        for value in sorted(groups.unique()):
            mask = groups.eq(value).to_numpy()
            n = int(mask.sum())
            result[column][value] = {"n": n, "error_rate": float(np.mean(np.asarray(y)[mask] != np.asarray(predicted)[mask])) if n >= min_samples else None, "suppressed": n < min_samples}
    return result


def prediction_latency(pipeline, X, repeats=100):
    """Single-record end-to-end prediction wall time, milliseconds."""
    timings = []
    for i in range(repeats):
        row = X.iloc[[i % len(X)]]
        start = time.perf_counter()
        pipeline.predict_proba(row)
        timings.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95)), "repeats": repeats}
