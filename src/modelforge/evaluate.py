"""Metrics for development-only ModelForge baseline evaluation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score


METRIC_NAMES = ("macro_f1", "accuracy", "macro_precision", "macro_recall", "balanced_accuracy")


def classification_metrics(y_true: Iterable[object], y_pred: Iterable[object]) -> dict[str, float]:
    """Calculate binary metrics with deterministic undefined-score handling."""

    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def summarize_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Return deterministic population mean and standard deviation per metric."""

    if not fold_metrics:
        raise ValueError("At least one fold metric result is required")
    return {
        metric: {
            "mean": float(np.mean([fold[metric] for fold in fold_metrics])),
            "std": float(np.std([fold[metric] for fold in fold_metrics], ddof=0)),
        }
        for metric in METRIC_NAMES
    }
