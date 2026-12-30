"""Network-free tests for the read-only dashboard smoke contract."""
import pytest
from scripts.smoke_dashboard import check_services


class FakeClient:
    def __init__(self, *, mlflow="ready"):
        self.mlflow = mlflow
        self.paths = []

    def get(self, path):
        self.paths.append(path)
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/services":
            return {"api": "ready", "database": "ready", "mlflow": self.mlflow}
        if path == "/v1/overview":
            return {"datasets": 1, "experiments": 2, "models": 1, "prediction_events": 3}
        return []


def test_smoke_checks_read_only_contracts():
    client = FakeClient()
    assert check_services(client)["overview"]["models"] == 1
    assert "/v1/registry/versions" in client.paths


def test_smoke_rejects_unavailable_tracking():
    with pytest.raises(RuntimeError, match="not ready"):
        check_services(FakeClient(mlflow="unavailable"))
