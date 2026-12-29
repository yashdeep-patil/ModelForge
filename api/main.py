"""Local, single-worker HTTP interface to the ModelForge engine.

Run Alembic migrations before startup. Only trusted administrators may write
the runtime/model directory; joblib checksums do not make untrusted files safe.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from modelforge.config import AppConfig
from modelforge.data import ValidationError, _headers
from modelforge.database import ActiveExperiment, Dataset, Experiment, ModelArtifact, MonitoringObservation, PredictionEvent, RegistryAlias, make_engine, make_sessions
from modelforge.predict import predict_batch, prepare_inference_frame
from modelforge.monitoring import aggregate
from modelforge.runtime_config import sqlite_url, validate_runtime_databases
from modelforge.service import RunConfig, load_run_model, run_automl
from api.holdout import HoldoutReservations, read_upload, split_upload


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str
    target_column: str = Field(min_length=1, max_length=100)
    excluded_columns: list[str] = Field(default_factory=list, max_length=100)
    positive_class: str | int | float | bool | None = None
    task_type: Literal["classification", "regression"] = "classification"
    candidates: list[str] | None = None
    tune: bool = False
    tuning_trials: int = Field(default=3, ge=1, le=15)
    budget_seconds: float = Field(default=600, gt=0, le=3600, allow_inf_nan=False)
    max_feature_cardinality: int = Field(default=1000, ge=2, le=100000)

    @model_validator(mode="after")
    def check_config(self):
        self.run_config()
        if self.task_type == "classification" and self.positive_class is None:
            raise ValueError("positive_class is required for classification")
        return self

    def run_config(self):
        candidates = self.candidates if self.candidates is not None else (["ridge", "random_forest", "xgboost"] if self.task_type == "regression" else ["logistic_regression", "random_forest", "xgboost"])
        return RunConfig(task_type=self.task_type, candidates=tuple(candidates), tune=self.tune, tuning_trials=self.tuning_trials, budget_seconds=self.budget_seconds, max_feature_cardinality=self.max_feature_cardinality)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str | None = Field(default=None, min_length=1, max_length=80)
    registry_name: str | None = Field(default=None, max_length=100)
    alias: Literal["candidate", "champion"] | None = None
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def select_model(self):
        if bool(self.model_id) == bool(self.registry_name and self.alias) or (self.model_id and (self.registry_name or self.alias)):
            raise ValueError("Specify either model_id or both registry_name and alias")
        return self


class AliasRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=1, max_length=80)


def create_app(database_url: str | None = None, runtime_root: Path | None = None, *, isolated_test: bool = False) -> FastAPI:
    root = Path(runtime_root or os.environ.get("MODELFORGE_RUNTIME_ROOT", "runtime")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    uploads = root / "uploads"
    uploads.mkdir(exist_ok=True)
    app_database_url = database_url or os.environ.get("MODELFORGE_DATABASE_URL") or sqlite_url(root / "modelforge.db")
    tracking_url = os.environ.get("MODELFORGE_MLFLOW_TRACKING_URI") or sqlite_url(root / "mlflow.db")
    validate_runtime_databases(app_database_url, tracking_url, isolated_test=isolated_test)
    engine = make_engine(app_database_url)
    sessions = make_sessions(engine)
    tracking_engine = make_engine(tracking_url)
    reservations = HoldoutReservations(root)
    tracker_lock = threading.RLock()
    monitoring_lock = threading.RLock()
    monitoring_pending: dict[str, dict] = {}
    tracker_instance = None

    def verify_tracking_schema():
        if isolated_test:
            return
        from mlflow.store.db.utils import _get_latest_schema_revision
        with tracking_engine.connect() as connection:
            heads = set(MigrationContext.configure(connection).get_current_heads())
        if heads != {_get_latest_schema_revision()}:
            raise ValueError("MLflow database migration required; run mlflow db upgrade")

    def tracker():
        nonlocal tracker_instance
        with tracker_lock:
            if tracker_instance is None:
                verify_tracking_schema()
                from modelforge.tracking import MLflowTracker
                tracker_instance = MLflowTracker(tracking_url, root / "mlflow-artifacts", isolated_test=isolated_test)
            return tracker_instance

    @asynccontextmanager
    async def lifespan(app):
        # Single worker only: startup recovery assumes no other worker owns jobs.
        try:
            with sessions.begin() as session:
                session.execute(update(Experiment).where(Experiment.status.in_(["queued", "running"])).values(status="interrupted", error="Process stopped before completion"))
                session.execute(delete(ActiveExperiment))
        except SQLAlchemyError:
            raise RuntimeError("Application database unavailable or migrations missing; verify connectivity and migration status") from None
        yield
        engine.dispose()
        tracking_engine.dispose()

    app = FastAPI(title="ModelForge", lifespan=lifespan)
    app.state.engine = engine
    app.state.sessions = sessions
    app.state.tracker = tracker

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        # Bound the entire multipart request before Starlette can spool an
        # arbitrarily large upload. Leave room for multipart envelope fields.
        limit = AppConfig().max_csv_bytes + 1024 * 1024
        length = request.headers.get("content-length")
        if length and length.isdecimal() and int(length) > limit:
            response = JSONResponse(status_code=413, content={"error": {"code": "request_too_large", "message": "Request exceeds size limit", "request_id": request.state.request_id}})
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                response = JSONResponse(status_code=413, content={"error": {"code": "request_too_large", "message": "Request exceeds size limit", "request_id": request.state.request_id}})
                response.headers["X-Request-ID"] = request.state.request_id
                return response
            chunks.append(chunk)
        request._body = b"".join(chunks)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse(status_code=exc.status_code, content={"error": {"code": "request_error", "message": exc.detail, "request_id": request.state.request_id}})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        details = [{key: error[key] for key in ("type", "loc", "msg") if key in error} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "validation_error", "message": "Invalid request", "details": details, "request_id": request.state.request_id}})

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        identifier = getattr(request.state, "request_id", uuid.uuid4().hex)
        return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "Internal server error", "request_id": identifier}}, headers={"X-Request-ID": identifier})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
                current = set(MigrationContext.configure(connection).get_current_heads())
        except Exception:
            raise HTTPException(503, "Database unavailable")
        expected = set(ScriptDirectory(str(Path(__file__).resolve().parents[1] / "migrations")).get_heads())
        if current != expected:
            raise HTTPException(503, "Database migration required: run alembic upgrade head using the API database configuration")
        if not isolated_test:
            try:
                verify_tracking_schema()
            except ValueError:
                raise HTTPException(503, "MLflow database migration required: run mlflow db upgrade with its database URL")
            except Exception:
                raise HTTPException(503, "MLflow database unavailable")
        return {"status": "ready"}

    @app.post("/v1/datasets", status_code=201)
    async def upload_dataset(file: UploadFile = File(...)):
        limit = AppConfig().max_csv_bytes
        chunks, size = [], 0
        while True:
            chunk = await file.read(min(65536, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk); size += len(chunk)
            if size > limit:
                raise HTTPException(413, "CSV exceeds upload limit")
        payload = b"".join(chunks)
        try:
            decoded = payload.decode("utf-8")
            headers = _headers(decoded)
            reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
            next(reader)
            count = 0
            for row in reader:
                if len(row) != len(headers):
                    raise ValueError("Inconsistent CSV row width")
                count += 1
                if count > AppConfig().max_rows:
                    raise ValueError("Too many rows")
            if not count or len(headers) > AppConfig().max_columns:
                raise ValueError("Invalid CSV dimensions")
        except (UnicodeError, csv.Error, ValueError) as exc:
            raise HTTPException(422, f"Invalid CSV: {exc}")
        dataset_id = str(uuid.uuid4())
        name = dataset_id + ".csv"
        path = uploads / name
        path.write_bytes(payload)
        try:
            with sessions.begin() as session:
                session.add(Dataset(id=dataset_id, path=name, sha256=hashlib.sha256(payload).hexdigest(), size_bytes=size))
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return {"id": dataset_id, "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": size}

    @app.get("/v1/datasets/{dataset_id}")
    def get_dataset(dataset_id: str):
        with sessions() as session:
            item = session.get(Dataset, dataset_id)
            if item is None:
                raise HTTPException(404, "Dataset not found")
            return {"id": item.id, "sha256": item.sha256, "size_bytes": item.size_bytes, "created_at": item.created_at}

    def run_background(experiment_id: str, dataset_path: Path, dataset_hash: str, request: ExperimentRequest):
        try:
            with sessions.begin() as session:
                item = session.get(Experiment, experiment_id)
                item.status = "running"
            if dataset_path.is_symlink() or hashlib.sha256(dataset_path.read_bytes()).hexdigest() != dataset_hash:
                raise ValueError("Stored dataset integrity check failed")
            def record_run_id(run_id):
                with sessions.begin() as session:
                    session.get(Experiment, experiment_id).mlflow_run_id = run_id
            result = run_automl(dataset_path, target_column=request.target_column, excluded_columns=tuple(request.excluded_columns), positive_class=request.positive_class, config=request.run_config(), run_root=root / "runs", model_root=root / "models", tracker=tracker(), on_tracking_start=record_run_id)
            with sessions.begin() as session:
                item = session.get(Experiment, experiment_id)
                item.status = "completed"
                item.result_json = json.dumps(result, allow_nan=False)
                tracking = result["tracking"]
                item.mlflow_run_id = tracking["run_id"]
                session.add(ModelArtifact(id=result["model_id"], experiment_id=experiment_id, registry_name=tracking["registry_name"], registry_version=tracking["registry_version"], bundle_sha256=tracking["bundle_sha256"], model_sha256=tracking["model_sha256"]))
                session.flush()
                from api.monitoring import ensure_reference
                ensure_reference(session, root, session.get(ModelArtifact, result["model_id"]))
                session.execute(delete(ActiveExperiment).where(ActiveExperiment.experiment_id == experiment_id))
        except Exception as exc:
            with sessions.begin() as session:
                item = session.get(Experiment, experiment_id)
                if item:
                    item.status = "failed"
                    # Library and database exceptions can embed connection URLs,
                    # credentials, or private data. Only expose known validation
                    # and deadline messages through the application API.
                    if isinstance(exc, ValidationError):
                        item.error = f"{type(exc).__name__}: {exc}"[:4000]
                    elif isinstance(exc, TimeoutError):
                        item.error = "TimeoutError: Training or a dependency timed out."
                    else:
                        item.error = f"{type(exc).__name__}: Experiment failed; details withheld."
                session.execute(delete(ActiveExperiment).where(ActiveExperiment.experiment_id == experiment_id))

    @app.post("/v1/experiments", status_code=202)
    def start_experiment(body: ExperimentRequest, background: BackgroundTasks):
        experiment_id = str(uuid.uuid4())
        try:
            with reservations.lock, sessions.begin() as session:
                dataset = session.get(Dataset, body.dataset_id)
                if dataset is None:
                    raise HTTPException(404, "Dataset not found")
                if dataset.path != dataset.id + ".csv":
                    raise HTTPException(500, "Invalid stored dataset path")
                path, dataset_hash = uploads / dataset.path, dataset.sha256
                recorded = reservations.recorded_split(dataset_hash)
                if recorded is not None:
                    try:
                        _, split = split_upload(read_upload(root, dataset), body.target_column,
                                                body.excluded_columns, body.task_type)
                    except ValidationError as exc:
                        raise HTTPException(422, str(exc)) from exc
                    if split.manifest["split_hash"] != recorded:
                        raise HTTPException(409, "This CSV already has a different reserved holdout. Use the original split settings.")
                session.add(Experiment(id=experiment_id, dataset_id=dataset.id, status="queued", config_json=body.model_dump_json()))
                session.flush()
                session.add(ActiveExperiment(id=1, experiment_id=experiment_id))
                session.flush()
        except IntegrityError:
            raise HTTPException(409, "An experiment is already active")
        background.add_task(run_background, experiment_id, path, dataset_hash, body)
        return {"id": experiment_id, "status": "queued"}

    def experiment_json(item):
        return {"id": item.id, "dataset_id": item.dataset_id, "status": item.status, "config": json.loads(item.config_json), "result": json.loads(item.result_json) if item.result_json else None, "error": item.error, "created_at": item.created_at, "updated_at": item.updated_at}

    @app.get("/v1/experiments")
    def list_experiments():
        with sessions() as session:
            return [experiment_json(item) for item in session.scalars(select(Experiment).order_by(Experiment.created_at.desc()).limit(100))]

    @app.get("/v1/experiments/{experiment_id}")
    def get_experiment(experiment_id: str):
        with sessions() as session:
            item = session.get(Experiment, experiment_id)
            if not item:
                raise HTTPException(404, "Experiment not found")
            return experiment_json(item)

    def reference(session, item):
        experiment = session.get(Experiment, item.experiment_id)
        return {"model_id": item.id, "run_id": experiment.mlflow_run_id, "registry_name": item.registry_name, "registry_version": item.registry_version, "bundle_sha256": item.bundle_sha256, "model_sha256": item.model_sha256}

    @app.get("/v1/experiments/{experiment_id}/tracking")
    def experiment_tracking(experiment_id: str):
        with sessions() as session:
            item = session.get(Experiment, experiment_id)
            if not item:
                raise HTTPException(404, "Experiment not found")
            artifact = session.scalar(select(ModelArtifact).where(ModelArtifact.experiment_id == item.id))
            if not item.mlflow_run_id:
                raise HTTPException(404, "No registered tracking reference")
            if not artifact:
                return {"run_id": item.mlflow_run_id, "status": item.status, "registry": None}
            ref = reference(session, artifact)
            try:
                tracker().verify(ref, root / "models")
            except Exception:
                raise HTTPException(503, "Tracking or registry reference could not be verified")
            return ref

    @app.get("/v1/registry/versions")
    def registry_versions():
        with sessions() as session:
            records = [reference(session, item) for item in session.scalars(select(ModelArtifact).where(ModelArtifact.registry_version.is_not(None)))]
            try:
                for record in records:
                    tracker().verify(record, root / "models")
                known = {(record["registry_name"], record["registry_version"]) for record in records}
                actual = set()
                for name in ("modelforge-classification", "modelforge-regression"):
                    actual.update((name, str(version.version)) for version in tracker().client.search_model_versions(f"name = '{name}'"))
                if known != actual:
                    raise HTTPException(409, "Registry versions disagree with application database; reconciliation required")
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(503, "Registry references could not be verified")
            return records

    def change_alias(name: str, alias: str, model_id: str, *, require_previous: bool = False):
        if alias not in {"candidate", "champion"}:
            raise HTTPException(422, "Unsupported registry alias")
        with tracker_lock:
            with sessions.begin() as session:
                item = session.get(ModelArtifact, model_id)
                if not item or item.registry_name != name or not item.registry_version:
                    raise HTTPException(404, "Registered model version not found")
                ref = reference(session, item)
                current = session.get(RegistryAlias, (name, alias))
                current_item = session.get(ModelArtifact, current.model_id) if current else None
                if require_previous and (not current_item or int(item.registry_version) >= int(current_item.registry_version)):
                    raise HTTPException(409, "Rollback requires an earlier verified version than the current champion")
                try:
                    tracker().verify(ref, root / "models")
                    remote = tracker().alias_version(name, alias)
                    if remote != (current_item.registry_version if current_item else None):
                        raise HTTPException(409, "Registry alias disagrees with application database; reconciliation required")
                    tracker().client.set_registered_model_alias(name, alias, item.registry_version)
                    if current:
                        current.model_id = item.id
                    else:
                        session.add(RegistryAlias(registry_name=name, alias=alias, model_id=item.id))
                except HTTPException:
                    raise
                except Exception:
                    raise HTTPException(503, "Registry alias update failed; verify and reconcile before retrying")
                return {"registry_name": name, "alias": alias, "model_id": item.id, "version": item.registry_version}

    @app.post("/v1/registry/{name}/candidate")
    def set_candidate(name: str, body: AliasRequest):
        return change_alias(name, "candidate", body.model_id)

    @app.post("/v1/registry/{name}/promote")
    def promote(name: str, body: AliasRequest):
        return change_alias(name, "champion", body.model_id)

    @app.post("/v1/registry/{name}/rollback")
    def rollback(name: str, body: AliasRequest):
        return change_alias(name, "champion", body.model_id, require_previous=True)

    @app.get("/v1/models")
    def list_models():
        with sessions() as session:
            return [{"id": item.id, "experiment_id": item.experiment_id, "created_at": item.created_at} for item in session.scalars(select(ModelArtifact).limit(100))]

    @app.get("/v1/models/{model_id}")
    def get_model(model_id: str):
        with sessions() as session:
            item = session.get(ModelArtifact, model_id)
            if not item:
                raise HTTPException(404, "Model not found")
            return {"id": item.id, "experiment_id": item.experiment_id, "created_at": item.created_at}

    @app.post("/v1/predict")
    def predict(body: PredictionRequest):
        started = time.perf_counter()
        with sessions() as session:
            model_id = body.model_id
            if body.alias:
                alias = session.get(RegistryAlias, (body.registry_name, body.alias))
                if not alias:
                    raise HTTPException(404, "Registry alias not found")
                model_id = alias.model_id
            item = session.get(ModelArtifact, model_id)
            if item is None:
                raise HTTPException(404, "Model not found")
            registry_ref = reference(session, item) if item.registry_version else None
            registry_version = item.registry_version
        try:
            if registry_ref:
                try:
                    tracker().verify(registry_ref, root / "models")
                    if body.alias and tracker().alias_version(body.registry_name, body.alias) != registry_version:
                        raise HTTPException(409, "Registry alias disagrees with application database; reconciliation required")
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(503, "Model registry or artifact verification failed") from exc
            bundle = load_run_model(root / "models", model_id)
            result = predict_batch(bundle, body.rows)
        except Exception as exc:
            with sessions.begin() as session:
                session.add(PredictionEvent(id=str(uuid.uuid4()), model_id=model_id, row_count=0, duration_ms=(time.perf_counter() - started) * 1000, status="error"))
            if isinstance(exc, (ValidationError, ValueError)):
                raise HTTPException(422, str(exc)) from exc
            raise
        with monitoring_lock:
            pending = monitoring_pending.get(model_id)
            merged = None
            with sessions.begin() as session:
                session.add(PredictionEvent(id=str(uuid.uuid4()), model_id=model_id, row_count=len(body.rows), duration_ms=result["duration_ms"], status="success"))
                from api.monitoring import ensure_reference
                try:
                    monitor_reference = ensure_reference(session, root, session.get(ModelArtifact, model_id), bundle)
                    counts = aggregate(prepare_inference_frame(bundle, body.rows), json.loads(monitor_reference.profile_json))
                    if pending:
                        merged = {name: {"rows": item["rows"] + pending[name]["rows"], "missing": item["missing"] + pending[name]["missing"], "bins": [a + b for a, b in zip(item["bins"], pending[name]["bins"])]} for name, item in counts.items()}
                    else:
                        merged = counts
                    rows = next(iter(merged.values()))["rows"]
                    if rows >= 30:
                        session.add(MonitoringObservation(id=str(uuid.uuid4()), model_id=model_id, row_count=rows, counts_json=json.dumps(merged, allow_nan=False)))
                except (ValueError, OSError, ValidationError):
                    result["monitoring_status"] = "reference_unavailable"
            if merged:
                if rows >= 30:
                    monitoring_pending.pop(model_id, None)
                else:
                    monitoring_pending[model_id] = merged
        return result

    from api.dashboard import install_dashboard_routes
    from api.monitoring import install_monitoring_routes
    install_dashboard_routes(app, sessions, root, tracker, reservations)
    install_monitoring_routes(app, sessions, root)
    return app


app = create_app()
