"""Read-only dashboard views and bounded development-only explanations."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.database import Dataset, Experiment, ModelArtifact, PredictionEvent, RegistryAlias
from modelforge.predict import prepare_inference_frame
from modelforge.service import load_run_model
from modelforge.split import split_dataset
from api.holdout import read_upload, split_upload


class ProfileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_column: str = Field(min_length=1, max_length=100)
    excluded_columns: list[str] = Field(default_factory=list, max_length=100)
    task_type: Literal["classification", "regression"] = "classification"
    include_intelligence: bool = False


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[dict[str, Any]] | None = Field(default=None, min_length=1, max_length=1)


def numeric_distribution(series):
    values = series.to_numpy(dtype=float, na_value=np.nan)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"bins": [], "observed": 0}
    low, high = float(values.min()), float(values.max())
    if low == high:
        bins = [{"lower": low, "upper": high, "count": len(values)}]
    else:
        # Scale before computing edges to avoid overflow on finite, extreme inputs.
        scale = max(abs(low), abs(high))
        inner_edges = np.linspace(low / scale, high / scale, 13)[1:-1] * scale
        edges = np.unique(np.r_[low, inner_edges.clip(low, high), high])
        indices = np.searchsorted(edges[1:-1], values, side="right")
        counts = np.bincount(indices, minlength=len(edges) - 1)
        bins = [
            {"lower": float(left), "upper": float(right), "count": int(count)}
            for left, right, count in zip(edges, edges[1:], counts)
        ]
    return {"bins": bins, "observed": len(values)}


def development_intelligence(development, feature_columns, target, task_type):
    """Only accept the validated development partition at the call site."""
    preview_columns = [*feature_columns[:16], target]
    preview = development.loc[:, preview_columns].sample(n=min(20, len(development)), random_state=42)

    def preview_value(value):
        if pd.isna(value) or isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, str) and len(value) > 160:
            return value[:159] + "…"
        return value

    numeric = development.loc[:, list(feature_columns)].select_dtypes(include="number")
    distributions = {name: numeric_distribution(numeric[name]) for name in numeric}
    eligible = [
        name for name, dist in distributions.items()
        if len(dist["bins"]) > 1
    ]
    correlation_data = numeric.loc[:, eligible[:12]].replace([np.inf, -np.inf], np.nan)
    # Rescale inputs to avoid overflow while preserving Pearson correlation.
    correlations = (correlation_data / correlation_data.abs().max()).corr(min_periods=3)
    target_distribution = (
        [{"label": str(label), "count": int(count)} for label, count in development[target].value_counts().items()]
        if task_type == "classification" else numeric_distribution(development[target])
    )
    return {
        "preview": {
            "columns": preview_columns,
            "rows": [[preview_value(value) for value in row] for row in preview.itertuples(index=False, name=None)],
        },
        "numeric_distributions": distributions,
        "target_distribution": target_distribution,
        "correlations": {
            "columns": correlations.columns.tolist(),
            "eligible_features": len(eligible),
            "values": correlations.astype(object).where(correlations.notna(), None).to_numpy().tolist(),
        },
    }


def attribution_limitation(output_space):
    limitation = "Attributions describe model behavior, not causation."
    if output_space == "log_odds":
        limitation += " Log-odds contributions are not probability changes."
    elif output_space == "probability":
        limitation += " Model probabilities may be uncalibrated."
    return limitation


def install_dashboard_routes(app, sessions, root: Path, tracker, reservations):
    def source_for(session, dataset_id):
        dataset = session.get(Dataset, dataset_id)
        if not dataset:
            raise HTTPException(404, "Dataset not found")
        return dataset, read_upload(root, dataset)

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
        configuration = (body.target_column, tuple(sorted(set(body.excluded_columns))), body.task_type)
        try:
            validated, split = split_upload(payload, *configuration)
        except ValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        dev = split.development
        labels = dev[body.target_column].unique().tolist() if body.task_type == "classification" else []
        with sessions() as session:
            reservations.reserve_profile(session, validated.dataset_hash, payload,
                                         split.manifest["split_hash"], configuration)
        features = dev.loc[:, list(validated.feature_columns)]
        result = {"scope": "development", "dataset_hash": validated.dataset_hash, "split_hash": split.manifest["split_hash"], "development_rows": len(dev), "holdout_rows": len(split.holdout), "feature_count": len(validated.feature_columns), "exact_duplicates_removed": validated.duplicates_removed, "development_duplicate_feature_rows": int(features.duplicated(keep=False).sum()), "labels": labels, "features": [{"name": name, "dtype": str(features[name].dtype), "missing": int(features[name].isna().sum()), "distinct": int(features[name].nunique(dropna=True))} for name in validated.feature_columns]}
        if body.include_intelligence:
            result["intelligence"] = development_intelligence(dev, validated.feature_columns, body.target_column, body.task_type)
        return result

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
            return {"scope": "individual input" if body.rows else "development sample", "background_rows": len(background), "sample_rows": len(sample), "output_space": explained["output_space"], "positive_class": explained["positive_class"], "max_additivity_error": explained["max_additivity_error"], "base_value": base_value, "model_output": base_value + float(values[0].sum()) if body.rows else None, "features": [{"name": name, "value": float(values[0, i]) if body.rows else float(np.mean(np.abs(values[:, i])))} for i, name in enumerate(explained["original_features"])], "limitation": attribution_limitation(explained["output_space"])}
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
