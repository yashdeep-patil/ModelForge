"""Resource-bounded adapter for the public synthetic workspace."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modelforge.config import AppConfig
from modelforge.data import load_and_validate_csv
from modelforge.monitoring import aggregate, build_reference, compare
from modelforge.predict import predict_batch
from modelforge.service import RunConfig, load_run_model, run_automl
from modelforge.split import split_dataset

DATASET_ROWS = 160
BATCH_ROWS = 32
TRAINING_ATTEMPTS = 4
PREDICTION_REQUESTS = 12
SHAP_BACKGROUND = 16
SHAP_SAMPLES = 8
TRAINING_BUDGET = 20
TUNING_TRIALS = 2
COOLDOWN_SECONDS = 10
TASKS = {"classification": "logistic_regression", "regression": "ridge"}
SCENARIOS = {"Reference-like": 0.0, "Shifted": 4.0}
VALIDATION = AppConfig(max_rows=DATASET_ROWS, max_columns=4, max_csv_bytes=32_768)


class DemoLimit(RuntimeError):
    """A public request was rejected before starting expensive work."""


class ComputeGate:
    """One expensive operation per process, with no pending queue."""

    def __init__(self, *, cooldown=COOLDOWN_SECONDS, clock=monotonic):
        self._lock = Lock()
        self._clock = clock
        self._cooldown = cooldown
        self._next_start = float("-inf")

    @contextmanager
    def admit(self):
        if not self._lock.acquire(blocking=False):
            raise DemoLimit("The demo is busy. Try again shortly.")
        try:
            now = self._clock()
            if now < self._next_start:
                raise DemoLimit("Wait briefly before requesting more training or SHAP work.")
            self._next_start = now + self._cooldown
            yield
        finally:
            self._lock.release()


COMPUTE_GATE = ComputeGate()
INFERENCE_GATE = ComputeGate(cooldown=0)


def _features(rows, *, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "signal": rng.normal(loc=shift, size=rows),
        "scale": rng.uniform(0.0, 4.0, size=rows),
        "segment": rng.choice(["A", "B"], size=rows),
    })


def synthetic_split(task):
    if task not in TASKS:
        raise ValueError("Unsupported demo task")
    frame = _features(DATASET_ROWS, seed=17)
    rng = np.random.default_rng(31)
    score = 1.6 * frame["signal"] + 0.5 * frame["scale"] + (frame["segment"] == "B")
    score += rng.normal(0, 0.45, size=DATASET_ROWS)
    frame["target"] = np.where(score > 1.5, "yes", "no") if task == "classification" else score
    source = frame.to_csv(index=False).encode()
    dataset = load_and_validate_csv(source, target_column="target", task_type=task, config=VALIDATION)
    return source, split_dataset(dataset, VALIDATION)


def _fit(task, tune):
    source, split = synthetic_split(task)
    config = RunConfig(
        task_type=task, validation=VALIDATION, candidates=(TASKS[task],),
        tune=tune, tuning_trials=TUNING_TRIALS, budget_seconds=TRAINING_BUDGET,
        max_feature_cardinality=4,
    )
    with TemporaryDirectory(prefix="modelforge-public-") as directory:
        scratch = Path(directory)
        report = run_automl(
            source, target_column="target", positive_class="yes" if task == "classification" else None,
            config=config, run_root=scratch / "runs", model_root=scratch / "models",
        )
        if report["split_hash"] != split.manifest["split_hash"]:
            raise RuntimeError("Demo and training splits differ")
        bundle = load_run_model(scratch / "models", report["model_id"])
    development = split.development.loc[:, list(bundle["schema"]["feature_names"])].copy()
    metric_names = ("accuracy", "macro_f1", "roc_auc") if task == "classification" else ("rmse", "mae", "r2")
    tuning = report["tuning"] or {}
    return DemoRun(
        task=task, algorithm=report["selected"], bundle=bundle, development=development,
        metrics={key: report["evaluation"][key] for key in metric_names},
        holdout_rows=len(split.holdout),
        trials=[{key: trial[key] for key in ("number", "status", "value")} for trial in tuning.get("trials", [])],
        reference=build_reference(development, bundle["schema"]["feature_kinds"]),
    )


@dataclass
class DemoRun:
    task: str
    algorithm: str
    bundle: dict
    development: pd.DataFrame
    metrics: dict
    holdout_rows: int
    trials: list[dict]
    reference: dict
    observations: list[dict] = field(default_factory=list)
    latest: dict | None = None
    explanation: dict | None = None
    explanation_attempted: bool = False

    def predict(self, scenario, *, batch):
        if scenario not in SCENARIOS or type(batch) is not bool:
            raise ValueError("Unsupported synthetic prediction preset")
        with INFERENCE_GATE.admit():
            if len(self.observations) >= PREDICTION_REQUESTS:
                raise DemoLimit("This model has reached its prediction limit.")
            frame = _features(
                BATCH_ROWS if batch else 1,
                seed=29 + len(self.observations), shift=SCENARIOS[scenario],
            )
            result = predict_batch(self.bundle, frame.to_dict("records"))
            self.observations.append(aggregate(frame, self.reference))
            self.latest = result
        return result

    def monitoring(self):
        return compare(self.reference, self.observations)

    def explain(self, gate=COMPUTE_GATE):
        if self.explanation is not None:
            return self.explanation
        with gate.admit():
            if self.explanation is not None:
                return self.explanation
            if self.explanation_attempted:
                raise DemoLimit("SHAP was already attempted for this model.")
            self.explanation_attempted = True
            from modelforge.explain import explain

            with threadpool_limits(limits=1):
                result = explain(
                    self.bundle,
                    self.development.sample(n=SHAP_BACKGROUND, random_state=42),
                    self.development.sample(n=SHAP_SAMPLES, random_state=43),
                )
            values = result["aggregated_values"]
            self.explanation = {
                "features": list(zip(result["original_features"], np.abs(values).mean(axis=0))),
                "output_space": result["output_space"], "positive_class": result["positive_class"],
                "max_additivity_error": result["max_additivity_error"],
            }
            return self.explanation


@dataclass
class DemoSession:
    attempts: int = 0
    run: DemoRun | None = None

    def train(self, task, *, tune, gate=COMPUTE_GATE):
        if task not in TASKS or type(tune) is not bool:
            raise ValueError("Unsupported demo training configuration")
        with gate.admit():
            if self.attempts >= TRAINING_ATTEMPTS:
                raise DemoLimit("This browser session has reached its training limit.")
            self.attempts += 1
            self.run = _fit(task, tune)
        return self.run
