"""Reference creation and aggregate monitoring views for verified models."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np
from fastapi import HTTPException
from sqlalchemy import select

from modelforge.data import load_and_validate_csv
from modelforge.database import Dataset, Experiment, ModelArtifact, MonitoringObservation, MonitoringReference, PredictionEvent
from modelforge.monitoring import DriftConfig, build_reference, compare
from modelforge.service import load_run_model
from modelforge.split import split_dataset


def _merge_counts(existing, incoming):
    """Accumulate per-feature counts without retaining individual observations."""
    if existing is None:
        return incoming
    if set(existing) != set(incoming):
        raise ValueError("Inconsistent monitoring feature counts")
    return {name: {"rows": existing[name]["rows"] + item["rows"],
                   "missing": existing[name]["missing"] + item["missing"],
                   "bins": [a + b for a, b in zip(existing[name]["bins"], item["bins"], strict=True)]}
            for name, item in incoming.items()}


def ensure_reference(session, root, model: ModelArtifact, bundle=None):
    existing = session.get(MonitoringReference, model.id)
    if existing:
        return existing
    experiment = session.get(Experiment, model.experiment_id)
    if not experiment or not experiment.result_json:
        raise ValueError("Experiment metadata is unavailable for the monitoring reference")
    result, config = json.loads(experiment.result_json), json.loads(experiment.config_json)
    dataset = session.get(Dataset, experiment.dataset_id)
    if not dataset or dataset.path != dataset.id + ".csv":
        raise ValueError("Reference dataset is unavailable")
    path = root / "uploads" / dataset.path
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError("Reference dataset is unavailable or exceeds the size limit")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != dataset.sha256:
        raise ValueError("Reference dataset integrity check failed")
    data = load_and_validate_csv(payload, target_column=config["target_column"], excluded_columns=config.get("excluded_columns", []), task_type=config["task_type"])
    split = split_dataset(data)
    if data.dataset_hash != result.get("dataset_hash") or split.manifest["split_hash"] != result.get("split_hash"):
        raise ValueError("Reference dataset or split hash does not match the model")
    bundle = bundle or load_run_model(root / "models", model.id)
    schema = bundle["schema"]
    if list(data.feature_columns) != list(schema["feature_names"]):
        raise ValueError("Reference feature schema does not match the model")
    profile = build_reference(split.development.loc[:, list(data.feature_columns)], schema["feature_kinds"])
    existing = MonitoringReference(model_id=model.id, dataset_hash=data.dataset_hash, split_hash=split.manifest["split_hash"], profile_json=json.dumps(profile, allow_nan=False))
    session.add(existing)
    session.flush()
    return existing


def install_monitoring_routes(app, sessions, root):
    @app.get("/v1/monitoring/{model_id}")
    def monitoring(model_id: str, min_samples: int = 30, psi_warning: float = .1, psi_critical: float = .25, ks_warning: float = .1, ks_critical: float = .2, missing_warning: float = .1, missing_critical: float = .2, unseen_warning: float = .05, unseen_critical: float = .2):
        try:
            config = DriftConfig(min_samples, psi_warning, psi_critical, ks_warning, ks_critical, missing_warning, missing_critical, unseen_warning, unseen_critical)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        with sessions.begin() as session:
            model = session.get(ModelArtifact, model_id)
            if not model:
                raise HTTPException(404, "Model not found")
            try:
                reference = ensure_reference(session, root, model)
            except (ValueError, OSError) as exc:
                raise HTTPException(409, f"Monitoring reference unavailable: {exc}") from exc
            profile = json.loads(reference.profile_json)
            daily = defaultdict(lambda: {"requests": 0, "rows": 0, "errors": 0})
            durations, requests, errors, processed = [], 0, 0, 0
            events = session.scalars(select(PredictionEvent).where(PredictionEvent.model_id == model_id).order_by(PredictionEvent.created_at)).yield_per(500)
            for event in events:
                day = event.created_at.date().isoformat()
                daily[day]["requests"] += 1
                daily[day]["rows"] += event.row_count if event.status == "success" else 0
                daily[day]["errors"] += int(event.status != "success")
                requests += 1
                errors += int(event.status != "success")
                if event.status == "success":
                    processed += event.row_count
                    durations.append(event.duration_ms)
            daily_observations, total_observations = {}, None
            observations = session.scalars(select(MonitoringObservation).where(MonitoringObservation.model_id == model_id).order_by(MonitoringObservation.created_at)).yield_per(500)
            for observation in observations:
                day = observation.created_at.date().isoformat()
                daily[day]
                counts = json.loads(observation.counts_json)
                daily_observations[day] = _merge_counts(daily_observations.get(day), counts)
                total_observations = _merge_counts(total_observations, counts)
            for day, values in daily.items():
                daily_features = compare(profile, [daily_observations[day]] if day in daily_observations else [], config)["features"]
                values["warning_features"] = sum(feature["status"] == "warning" for feature in daily_features)
                values["critical_features"] = sum(feature["status"] == "critical" for feature in daily_features)
                values["insufficient_features"] = sum(feature["status"] == "insufficient_data" for feature in daily_features)
            drift = compare(profile, [total_observations] if total_observations else [], config)
            return {"model_id": model_id, "reference": {"dataset_hash": reference.dataset_hash, "split_hash": reference.split_hash, "rows": profile["rows"], "created_at": reference.created_at}, "operational": {"requests": requests, "rows": processed, "errors": errors, "error_rate": errors / requests if requests else 0., "p50_ms": float(np.percentile(durations, 50)) if durations else None, "p95_ms": float(np.percentile(durations, 95)) if durations else None}, "history": [{"date": day, **values} for day, values in sorted(daily.items())], "drift": drift}
