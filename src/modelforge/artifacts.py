"""Trusted local model bundles; checksums do not make untrusted pickle safe.

Only administrators may write the model root, manifests and MF-09 checkpoints.
Never accept user-uploaded joblib or allow users to modify the trusted root.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib


FILES = {"pipeline.joblib", "schema.json", "report.json", "manifest.json"}
ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,79}\Z")


def _safe_id(model_id: str) -> None:
    if not isinstance(model_id, str) or not ID_PATTERN.fullmatch(model_id):
        raise ValueError("Invalid model identifier")


def _unsafe_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def publish_bundle(model_root: Path, model_id: str, checkpoint: Path, report_path: Path, provenance: dict) -> Path:
    """Publish an MF-09 checkpoint after checking its trusted evaluation report."""
    _safe_id(model_id)
    root = Path(model_root)
    root.mkdir(parents=True, exist_ok=True)
    if _unsafe_link(root) or _unsafe_link(checkpoint) or _unsafe_link(report_path):
        raise ValueError("Unsafe linked path")
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    checkpoint_bytes = checkpoint.read_bytes()
    if _sha(checkpoint_bytes) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum does not match evaluation report")
    # Deserialization is permitted only because both inputs are trusted local files.
    checkpoint_data = joblib.load(io.BytesIO(checkpoint_bytes))
    task_type = checkpoint_data.get("task_type", "classification")
    if checkpoint_data["frozen_hash"] != report["frozen_hash"] or (task_type == "classification" and checkpoint_data["label_mapping"] != report["frozen"]["label_mapping"]):
        raise ValueError("Checkpoint and evaluation report disagree")
    schema = {"feature_names": list(checkpoint_data["schema"].feature_names), "feature_kinds": list(checkpoint_data["schema"].feature_kinds), "task_type": task_type}
    if task_type == "classification":
        schema.update(label_mapping=checkpoint_data["label_mapping"], positive_class=report["frozen"]["positive_class"])
    if "original_labels" in checkpoint_data:
        schema["original_labels"] = checkpoint_data["original_labels"]
    destination = root / model_id
    if destination.exists():
        raise FileExistsError(f"Model already published: {model_id}")
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    try:
        (staging / "pipeline.joblib").write_bytes(checkpoint_bytes)
        (staging / "schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")
        (staging / "report.json").write_bytes(report_bytes)
        manifest = {"model_id": model_id, "task_type": task_type, "created_at": datetime.now(timezone.utc).isoformat(), "checksums": {name: _sha((staging / name).read_bytes()) for name in sorted(FILES - {"manifest.json"})}, "dataset_hash": report["frozen"]["dataset_hash"], "split_hash": report["frozen"]["split_hash"], "hyperparameters": report["frozen"]["hyperparameters"], "label_mapping": schema.get("label_mapping"), **provenance}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        os.rename(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def load_bundle(model_root: Path, model_id: str) -> dict:
    """Load only from an access-controlled local root after verifying checksums."""
    _safe_id(model_id)
    root = Path(model_root)
    directory = root / model_id
    if _unsafe_link(root) or _unsafe_link(directory) or not directory.is_dir():
        raise ValueError("Unsafe model directory")
    if {entry.name for entry in directory.iterdir()} != FILES:
        raise ValueError("Unexpected or missing bundle files")
    for name in FILES:
        p = directory / name
        if _unsafe_link(p) or not p.is_file():
            raise ValueError("Unsafe bundle file")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest.get("model_id") != model_id or set(manifest.get("checksums", {})) != FILES - {"manifest.json"}:
        raise ValueError("Invalid bundle manifest")
    content = {name: (directory / name).read_bytes() for name in FILES - {"manifest.json"}}
    if any(_sha(data) != manifest["checksums"][name] for name, data in content.items()):
        raise ValueError("Artifact checksum mismatch")
    schema, report = json.loads(content["schema.json"]), json.loads(content["report.json"])
    checkpoint = joblib.load(io.BytesIO(content["pipeline.joblib"]))
    if checkpoint["frozen_hash"] != report["frozen_hash"] or (schema.get("task_type", "classification") == "classification" and checkpoint["label_mapping"] != schema["label_mapping"]):
        raise ValueError("Bundle contents disagree")
    return {"pipeline": checkpoint["pipeline"], "schema": schema, "manifest": manifest, "report": report}
