"""Read-only checks against an already running local ModelForge API.

This checks service contracts; it does not upload datasets, train, change
registry aliases, or independently prove which database the server uses.
"""
from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.client import Client
from modelforge.runtime_config import sqlite_url, validate_runtime_databases


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def check_services(client: Client) -> dict:
    """Fail on unavailable dependencies or malformed API responses."""
    ready = client.get("/ready")
    services = client.get("/v1/services")
    overview = client.get("/v1/overview")
    if ready.get("status") != "ready" or any(services.get(key) != "ready" for key in ("api", "database", "mlflow")):
        raise RuntimeError("API, application database, or MLflow is not ready")
    for key in ("datasets", "experiments", "models", "prediction_events"):
        if type(overview.get(key)) is not int or overview[key] < 0:
            raise RuntimeError("Overview response is invalid")
    for path in ("/v1/datasets", "/v1/experiments", "/v1/models", "/v1/registry/versions", "/v1/registry/aliases"):
        if not isinstance(client.get(path), list):
            raise RuntimeError(f"Unexpected response from {path}")
    return {"ready": ready, "services": services, "overview": overview,
            "limitation": "Read-only contract check; database identity and training were not independently verified."}


def main() -> None:
    root = Path(os.environ.get("MODELFORGE_RUNTIME_ROOT", "runtime")).resolve()
    validate_runtime_databases(os.environ.get("MODELFORGE_DATABASE_URL") or sqlite_url(root / "modelforge.db"), os.environ.get("MODELFORGE_MLFLOW_TRACKING_URI") or sqlite_url(root / "mlflow.db"))
    print(json.dumps(check_services(Client()), indent=2, default=str))


if __name__ == "__main__":
    main()
