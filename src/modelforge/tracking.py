"""Local MLflow tracking and registry for verified ModelForge bundles.

MLflow storage is trusted, access-controlled local state. Logged models contain
learned preprocessing statistics and must be treated as potentially sensitive.
"""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from .artifacts import load_bundle


class TrackingError(RuntimeError):
    """Tracking or registry state could not be safely verified."""


def _save_tracking_model(pipeline, directory: Path) -> None:
    import mlflow.sklearn

    # The pipeline was constructed and fitted locally. Limit Skops to ModelForge's
    # categorical transformer and the types used by its supported estimators.
    mlflow.sklearn.save_model(
        pipeline, str(directory), pip_requirements=[],
        serialization_format="skops",
        skops_trusted_types=[
            "builtins.bytearray",
            "modelforge.preprocess._categorical_to_object",
            "numpy.dtype",
            "sklearn.tree._tree.Tree",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
            "xgboost.sklearn.XGBRegressor",
        ],
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_sha(directory: Path) -> str:
    """Hash names and contents of all files in an MLflow model directory."""
    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if not files or any(path.is_symlink() for path in directory.rglob("*")):
        raise TrackingError("Unsafe or empty MLflow model directory")
    for path in files:
        name = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(name).to_bytes(4, "big"))
        digest.update(name)
        digest.update(bytes.fromhex(_sha(path)))
    return digest.hexdigest()


def _scalars(value, prefix=""):
    """Only export numeric summaries, never user rows, labels or error text."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"per_class", "confusion_matrix", "calibration_curve", "error", "predicted_class"}:
                continue
            yield from _scalars(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        yield prefix, float(value)


class MLflowTracker:
    def __init__(self, tracking_uri: str, artifact_root: Path, *, isolated_test: bool = False):
        # MLflow's optional emoji URL print fails on Windows non-UTF-8 consoles.
        os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
        parsed = urlparse(tracking_uri)
        if parsed.scheme != "sqlite" or not parsed.path or parsed.path.endswith(":memory:"):
            raise ValueError("MLflow requires a local file-backed SQLite database")
        from .database import make_engine
        engine = make_engine(tracking_uri)
        with engine.connect():
            pass
        engine.dispose()
        self.uri = tracking_uri
        self.root = Path(artifact_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    def start(self, task_type: str) -> str:
        experiment = self.client.get_experiment_by_name("ModelForge")
        experiment_id = experiment.experiment_id if experiment else self.client.create_experiment("ModelForge", artifact_location=self.root.as_uri())
        run = self.client.create_run(experiment_id, tags={"mlflow.runName": "ModelForge AutoML", "modelforge.task_type": task_type})
        return run.info.run_id

    def fail(self, run_id: str) -> None:
        self.client.set_terminated(run_id, status="FAILED")

    def _metrics(self, run_id, metrics, prefix=""):
        for key, value in _scalars(metrics, prefix):
            self.client.log_metric(run_id, key, value)

    def _child(self, parent_id, name, record):
        parent = self.client.get_run(parent_id)
        run = self.client.create_run(parent.info.experiment_id, tags={"mlflow.parentRunId": parent_id, "mlflow.runName": name, "modelforge.status": str(record.get("status", "completed"))})
        for key, value in record.get("parameters", {}).items():
            self.client.log_param(run.info.run_id, key, str(value))
        self._metrics(run.info.run_id, record.get("metrics", {}))
        for index, value in enumerate(record.get("fit_seconds", [])):
            self.client.log_metric(run.info.run_id, "fit_seconds", float(value), step=index)
        if record.get("value") is not None:
            self._metrics(run.info.run_id, {"objective": record["value"]})
        for index, fold in enumerate(record.get("folds", [])):
            for key, value in _scalars(fold, "fold"):
                self.client.log_metric(run.info.run_id, key, value, step=index)
        state = str(record.get("status", "completed")).upper()
        self.client.set_terminated(run.info.run_id, status="FINISHED" if state in {"COMPLETE", "COMPLETED"} else "FAILED")

    def complete(self, run_id: str, report: dict, model_root: Path) -> dict:
        if report.get("status") != "completed" or not report.get("evaluation"):
            raise TrackingError("Only successfully evaluated runs can be registered")
        bundle_id = report["model_id"]
        bundle = load_bundle(model_root, bundle_id)
        bundle_hash = _sha(Path(model_root) / bundle_id / "manifest.json")
        frozen = report["frozen"]
        if any(bundle["manifest"].get(key) != report.get(key) for key in ("dataset_hash", "split_hash")):
            raise TrackingError("Bundle provenance disagrees with experiment")
        if bundle["report"].get("frozen_hash") != report.get("frozen_hash") or bundle["report"].get("frozen") != frozen or frozen.get("cv_fold_hash") != report.get("cv_fold_hash"):
            raise TrackingError("Frozen model or fold provenance disagrees with experiment")
        for key in ("dataset_hash", "split_hash", "cv_fold_hash", "config_hash", "frozen_hash"):
            self.client.set_tag(run_id, f"modelforge.{key}", str(report[key]))
        self.client.set_tag(run_id, "modelforge.bundle_id", bundle_id)
        self.client.set_tag(run_id, "modelforge.bundle_sha256", bundle_hash)
        self.client.log_param(run_id, "selected_algorithm", report["selected"])
        for key, value in frozen["hyperparameters"].items():
            self.client.log_param(run_id, f"selected.{key}", str(value))
        # Configuration contains limits and algorithm names, not dataset names or labels.
        self.client.log_dict(run_id, report["config"], "configuration.json")
        self.client.log_dict(run_id, report["provenance"], "provenance.json")
        self._metrics(run_id, report.get("baseline", {}).get("metrics", {}), "baseline")
        self._metrics(run_id, {"training_seconds": report.get("baseline", {}).get("training_time_seconds")}, "baseline")
        self._metrics(run_id, {"elapsed_seconds": (report.get("tuning") or {}).get("elapsed_seconds")}, "optimization")
        if "dummy" in report.get("candidates", {}):
            self._metrics(run_id, report["candidates"]["dummy"].get("metrics", {}), "baseline")
        self._metrics(run_id, report["evaluation"], "holdout")
        sanitized = {key: value for key, value in report["evaluation"].items() if key in {"accuracy", "macro_f1", "macro_precision", "macro_recall", "balanced_accuracy", "roc_auc", "average_precision", "brier_score", "rmse", "mae", "r2", "residual_mean", "residual_std"}}
        self.client.log_dict(run_id, sanitized, "evaluation.json")
        if report.get("explainability"):
            allowed = {key: value for key, value in report["explainability"].items() if key in {"sample_count", "background_count", "computation_seconds", "max_additivity_error"} and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)}
            for key, values in {"status": {"completed", "failed", "skipped"}, "output_space": {"prediction", "log_odds", "probability"}}.items():
                if report["explainability"].get(key) in values:
                    allowed[key] = report["explainability"][key]
            self.client.log_dict(run_id, allowed, "explainability-summary.json")
        for name, record in report.get("candidates", {}).items():
            self._child(run_id, f"candidate:{name}", record)
        for trial in (report.get("tuning") or {}).get("trials", []):
            self._child(run_id, f"trial:{trial['number']}", trial)
        # Save the exact evaluated in-memory pipeline in MLflow's sklearn flavor;
        # the trusted bundle remains the inference source.
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "model"
            _save_tracking_model(bundle["pipeline"], directory)
            model_hash = _tree_sha(directory)
            self.client.log_artifacts(run_id, str(directory), "model")
        name = f"modelforge-{report['config']['task_type']}"
        try:
            self.client.create_registered_model(name)
        except MlflowException as error:
            if error.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        source = self.client.get_run(run_id).info.artifact_uri.rstrip("/") + "/model"
        version = self.client.create_model_version(name, source, run_id, tags={"modelforge.bundle_id": bundle_id, "modelforge.bundle_sha256": bundle_hash, "modelforge.model_sha256": model_hash})
        self.client.set_terminated(run_id, status="FINISHED")
        return {"run_id": run_id, "registry_name": name, "registry_version": str(version.version), "bundle_sha256": bundle_hash, "model_sha256": model_hash}

    def verify(self, reference: dict, model_root: Path) -> None:
        bundle_id = reference["model_id"]
        load_bundle(model_root, bundle_id)
        if _sha(Path(model_root) / bundle_id / "manifest.json") != reference["bundle_sha256"]:
            raise TrackingError("Bundle checksum mismatch")
        version = self.client.get_model_version(reference["registry_name"], reference["registry_version"])
        tags = version.tags
        run = self.client.get_run(reference["run_id"])
        if version.status != "READY" or run.info.status != "FINISHED" or version.source != run.info.artifact_uri.rstrip("/") + "/model" or version.run_id != reference["run_id"] or tags.get("modelforge.bundle_id") != bundle_id or tags.get("modelforge.bundle_sha256") != reference["bundle_sha256"] or tags.get("modelforge.model_sha256") != reference["model_sha256"]:
            raise TrackingError("Registry and application references disagree")
        with tempfile.TemporaryDirectory() as temp:
            model_directory = Path(self.client.download_artifacts(reference["run_id"], "model", temp))
            if _tree_sha(model_directory) != reference["model_sha256"]:
                raise TrackingError("Registered model artifact checksum mismatch")

    def alias_version(self, name: str, alias: str) -> str | None:
        value = self.client.get_registered_model(name).aliases.get(alias)
        return str(value) if value is not None else None
