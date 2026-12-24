"""Capture reproducible experiment provenance without depending on demo scripts."""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from pathlib import Path


def collect_provenance(root: Path | None = None) -> dict:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost-cpu", "threadpoolctl", "PyYAML", "optuna", "mlflow", "SQLAlchemy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    versions["python"] = platform.python_version()
    sources = ("src/modelforge/preprocess.py", "src/modelforge/data.py", "src/modelforge/split.py", "src/modelforge/models.py", "src/modelforge/tuning.py", "src/modelforge/service.py", "src/modelforge/tracking.py", "configs/default.yaml")
    return {"git_commit": commit, "git_dirty": dirty, "dependency_versions": versions, "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources if (root / name).is_file()}}
