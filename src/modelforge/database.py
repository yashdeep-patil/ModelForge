"""Database state for the single-process local API."""
from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, Text, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    path: Mapped[str] = mapped_column(String(100), unique=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    size_bytes: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Experiment(Base):
    __tablename__ = "experiments"
    __table_args__ = (CheckConstraint("status IN ('queued', 'running', 'completed', 'failed', 'interrupted')", name="ck_experiment_status"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    config_json: Mapped[str] = mapped_column(Text)
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class ActiveExperiment(Base):
    __tablename__ = "active_experiment"
    __table_args__ = (CheckConstraint("id = 1", name="ck_single_active_slot"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), unique=True)


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), unique=True, index=True)
    registry_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    registry_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    bundle_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class PredictionEvent(Base):
    __tablename__ = "prediction_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_artifacts.id"), index=True)
    row_count: Mapped[int] = mapped_column(Integer)
    duration_ms: Mapped[float] = mapped_column()
    status: Mapped[str] = mapped_column(String(16), default="success", server_default="success")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class MonitoringReference(Base):
    __tablename__ = "monitoring_references"
    model_id: Mapped[str] = mapped_column(ForeignKey("model_artifacts.id"), primary_key=True)
    dataset_hash: Mapped[str] = mapped_column(String(64))
    split_hash: Mapped[str] = mapped_column(String(64))
    profile_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class MonitoringObservation(Base):
    __tablename__ = "monitoring_observations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_artifacts.id"), index=True)
    row_count: Mapped[int] = mapped_column(Integer)
    counts_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class RegistryAlias(Base):
    __tablename__ = "registry_aliases"
    __table_args__ = (CheckConstraint("alias IN ('candidate', 'champion')", name="ck_registry_alias"),)
    registry_name: Mapped[str] = mapped_column(String(100), primary_key=True)
    alias: Mapped[str] = mapped_column(String(16), primary_key=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_artifacts.id"), index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


@event.listens_for(Engine, "connect")
def _configure_sqlite(connection, _):
    if isinstance(connection, sqlite3.Connection):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def make_engine(url: str):
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite" or not parsed.database or parsed.database == ":memory:":
        raise ValueError("Only file-backed SQLite databases are supported")
    engine = create_engine(url, pool_pre_ping=True, connect_args={"check_same_thread": False, "timeout": 30})
    return engine


def make_sessions(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
