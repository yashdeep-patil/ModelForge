"""Read-only dashboard views and bounded development-only explanations."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.database import Dataset, Experiment, ModelArtifact, PredictionEvent, RegistryAlias
from modelforge.predict import prepare_inference_frame
from modelforge.service import load_run_model
from modelforge.split import split_dataset


class ProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_column: str = Field(min_length=1, max_length=100)
    excluded_columns: list[str] = Field(default_factory=list, max_length=100)
    task_type: Literal["classification", "regression"] = "classification"


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[dict[str, Any]] | None = Field(default=None, min_length=1, max_length=1)


def install_dashboard_routes(app, sessions, root: Path, tracker):
    def source_for(session, dataset_id):
        dataset = session.get(Dataset, dataset_id)
        if not dataset:
            raise HTTPException(404, "Dataset not found")
        if dataset.path != dataset.id + ".csv":
            raise HTTPException(500, "Invalid stored dataset path")
        path = root / "uploads" / dataset.path
        if path.is_symlink() or not path.is_file():
            raise HTTPException(409, "Stored dataset is unavailable")
        with path.open("rb") as stream:
            payload = stream.read(20 * 1024 * 1024 + 1)
        if len(payload) > 20 * 1024 * 1024 or hashlib.sha256(payload).hexdigest() != dataset.sha256:
            raise HTTPException(409, "Stored dataset integrity check failed")
        return dataset, payload

    def verified_model(session, model_id):
        item = session.get(ModelArtifact, model_id)
        if not item:
            raise HTTPException(404, "Model not found")
        experiment = session.get(Experiment, item.experiment_id)
        try:
            if item.registry_version:
                tracker().verify({"model_id": item.id, "run_id": experiment.mlflow_run_id, "registry_name": item.registry_name, "registry_version": item.registry_version, "bundle_sha256": item.bundle_sha256, "model_sha256": item.model_sha256}, root / "models")
            bundle = load_run_model(root / "models", item.id)
        except Exception as exc:
            raise HTTPException(503, "Model integrity verification failed") from exc
        return item, experiment, bundle

    @app.get("/v1/overview")
    def overview():
        with sessions() as session:
            count = lambda model: session.scalar(select(func.count()).select_from(model))
            recent = session.scalars(select(Experiment).order_by(Experiment.created_at.desc()).limit(8)).all()
            average = session.scalar(select(func.avg(PredictionEvent.duration_ms)))
            return {"datasets": count(Dataset), "experiments": count(Experiment), "models": count(ModelArtifact), "prediction_events": count(PredictionEvent), "average_prediction_ms": float(average) if average is not None else None, "recent": [{"id": item.id, "status": item.status, "created_at": item.created_at, "dataset_id": item.dataset_id} for item in recent]}

    @app.get("/v1/services")
    def services():
        try:
            with sessions() as session:
                session.execute(select(func.count()).select_from(Dataset)).scalar()
            database = "ready"
        except Exception:
            database = "unavailable"
        try:
            tracker().client.search_experiments(max_results=1)
            mlflow = "ready"
        except Exception:
            mlflow = "unavailable"
        return {"api": "ready", "database": database, "mlflow": mlflow}

    @app.get("/v1/datasets")
    def datasets():
        with sessions() as session:
            items = session.scalars(select(Dataset).order_by(Dataset.created_at.desc()).limit(100)).all()
            return [{"id": item.id, "sha256": item.sha256, "size_bytes": item.size_bytes, "created_at": item.created_at} for item in items]

    @app.get("/v1/datasets/{dataset_id}/structure")
    def structure(dataset_id: str):
        with sessions() as session:
            item, payload = source_for(session, dataset_id)
            from io import StringIO
            reader = csv.reader(StringIO(payload.decode("utf-8"), newline=""), strict=True)
            columns = next(reader)
            return {"id": item.id, "columns": columns, "rows": sum(1 for _ in reader), "column_count": len(columns), "scope": "dataset structure only"}

    @app.post("/v1/datasets/{dataset_id}/profile")
    def profile(dataset_id: str, body: ProfileRequest):
        with sessions() as session:
            _, payload = source_for(session, dataset_id)
        try:
            validated = load_and_validate_csv(payload, target_column=body.target_column, excluded_columns=body.excluded_columns, task_type=body.task_type)
            split = split_dataset(validated)
        except ValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        dev = split.development
        features = dev.loc[:, list(validated.feature_columns)]
        labels = dev[body.target_column].unique().tolist() if body.task_type == "classification" else []
        return {"scope": "development", "dataset_hash": validated.dataset_hash, "split_hash": split.manifest["split_hash"], "development_rows": len(dev), "holdout_rows": len(split.holdout), "feature_count": len(validated.feature_columns), "exact_duplicates_removed": validated.duplicates_removed, "development_duplicate_feature_rows": int(features.duplicated(keep=False).sum()), "labels": labels, "features": [{"name": name, "dtype": str(features[name].dtype), "missing": int(features[name].isna().sum()), "distinct": int(features[name].nunique(dropna=True))} for name in validated.feature_columns]}

    @app.get("/v1/models/{model_id}/schema")
    def model_schema(model_id: str):
        with sessions() as session:
            _, _, bundle = verified_model(session, model_id)
            return bundle["schema"]

    @app.get("/v1/registry/aliases")
    def aliases():
        with sessions() as session:
            entries = session.scalars(select(RegistryAlias)).all()
            result = []
            for entry in entries:
                model = session.get(ModelArtifact, entry.model_id)
                try:
                    if tracker().alias_version(entry.registry_name, entry.alias) != model.registry_version:
                        raise HTTPException(409, "Registry aliases require reconciliation")
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(503, "Registry aliases unavailable") from exc
                result.append({"registry_name": entry.registry_name, "alias": entry.alias, "model_id": entry.model_id, "version": model.registry_version})
            return result

    @app.get("/v1/benchmarks")
    def benchmarks():
        # Fixed, checked-in evaluation reports only; never rerun the holdouts.
        base = Path(__file__).resolve().parents[1] / "reports" / "evaluation"
        records = []
        for name, filename in (("Adult", "adult-92f157f65cb130b7.json"), ("WDBC", "wdbc-eccb75ea42bea414.json")):
            path = base / filename
            if path.is_file():
                report = json.loads(path.read_text(encoding="utf-8"))
                records.append({"dataset": name, "source": "Recorded MF-09 holdout evaluation", "task_type": "classification", "holdout_rows": report.get("holdout_rows"), "algorithm": report.get("frozen", {}).get("algorithm"), "winner": report.get("winner"), "baseline": report.get("baseline")})
        regression = base.parent / "benchmarks" / "auto_mpg.json"
        if regression.is_file():
            records.append(json.loads(regression.read_text(encoding="utf-8")))
        return records

    @app.get("/v1/experiments/{experiment_id}/residual-plot")
    def residual_plot(experiment_id: str):
        with sessions() as session:
            experiment = session.get(Experiment, experiment_id)
            if not experiment or not experiment.result_json:
                raise HTTPException(404, "Evaluation plot unavailable")
            run_id = json.loads(experiment.result_json).get("run_id", "")
        if not re.fullmatch(r"run-[a-f0-9]{32}", run_id):
            raise HTTPException(404, "Evaluation plot unavailable")
        path = root / "runs" / run_id / "regression_diagnostics.png"
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Evaluation plot unavailable")
        return FileResponse(path, media_type="image/png")

    @app.post("/v1/models/{model_id}/explain")
    def explain_model(model_id: str, body: ExplainRequest):
        from modelforge.explain import explain, feature_mapping
        with sessions() as session:
            _, experiment, bundle = verified_model(session, model_id)
            _, payload = source_for(session, experiment.dataset_id)
            config = json.loads(experiment.config_json)
            result = json.loads(experiment.result_json or "{}")
        try:
            data = load_and_validate_csv(payload, target_column=config["target_column"], excluded_columns=config.get("excluded_columns", []), task_type=config["task_type"])
            split = split_dataset(data)
            if data.dataset_hash != result.get("dataset_hash") or split.manifest["split_hash"] != result.get("split_hash"):
                raise ValidationError("Dataset or split hash disagrees with the trained experiment")
            dev = split.development.loc[:, list(data.feature_columns)]
            names, _ = feature_mapping(bundle["pipeline"].named_steps["preprocess"])
            if len(names) > 5000:
                raise ValidationError("Explanation exceeds the 5000 transformed feature limit")
            background = dev.sample(n=min(32, len(dev)), random_state=42)
            sample = prepare_inference_frame(bundle, body.rows) if body.rows else dev.sample(n=min(100, len(dev)), random_state=43)
            explained = explain(bundle, background, sample)
            values = explained["aggregated_values"]
            base_value = float(explained["base_values"][0]) if body.rows else None
            return {"scope": "individual input" if body.rows else "development sample", "background_rows": len(background), "sample_rows": len(sample), "output_space": explained["output_space"], "max_additivity_error": explained["max_additivity_error"], "base_value": base_value, "model_output": base_value + float(values[0].sum()) if body.rows else None, "features": [{"name": name, "value": float(values[0, i]) if body.rows else float(np.mean(np.abs(values[:, i])))} for i, name in enumerate(explained["original_features"])], "limitation": "Attributions describe model behavior, not causation. Log-odds are not probability changes."}
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
