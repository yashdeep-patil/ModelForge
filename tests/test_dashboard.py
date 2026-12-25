"""Network-free checks of the API client and dashboard overview."""
import httpx
import pytest
from streamlit.testing.v1 import AppTest
from ui.client import APIError, Client


def test_client_reports_structured_errors(monkeypatch):
    def fake_request(*args, **kwargs):
        return httpx.Response(422, json={"error": {"message": "Invalid target"}}, request=httpx.Request("GET", "http://127.0.0.1"))
    monkeypatch.setattr(httpx, "request", fake_request)
    try:
        Client().get("/v1/test")
    except APIError as error:
        assert "Invalid target" in str(error)
    else:
        raise AssertionError("Expected APIError")


def test_dashboard_overview_uses_api_values(monkeypatch):
    def fake_get(self, path):
        return {"/ready": {"status": "ready"}, "/v1/services": {"api": "ready", "database": "ready", "mlflow": "ready"}, "/v1/overview": {"datasets": 2, "experiments": 3, "models": 1, "prediction_events": 4, "average_prediction_ms": 5.0, "recent": []}, "/v1/benchmarks": []}[path]
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert [item.value for item in app.metric] == ["2", "3", "1", "4"]
    assert "A clearer view" in app.title[0].value


@pytest.mark.parametrize("page", ["Overview", "Dataset Intelligence", "Experiment Studio", "Evaluation", "Explainability", "Model Registry", "Predictions", "Monitoring"])
def test_dashboard_empty_pages_render(monkeypatch, page):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/overview":
            return {"datasets": 0, "experiments": 0, "models": 0, "prediction_events": 0, "average_prediction_ms": None, "recent": []}
        if path == "/v1/services":
            return {"api": "ready", "database": "ready", "mlflow": "ready"}
        return []
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = page
    app.run()
    assert not app.exception


def test_explanation_page_renders_api_result(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/models":
            return [{"id": "run-synthetic"}]
        if path.endswith("/schema"):
            return {"feature_names": ["x"], "feature_kinds": [["x", "numeric"]], "task_type": "regression"}
        raise AssertionError(path)
    def fake_post(self, path, payload=None, **kwargs):
        return {"scope": "development sample", "sample_rows": 10, "output_space": "prediction", "max_additivity_error": 0.0, "features": [{"name": "x", "value": 1.25}]}
    monkeypatch.setattr(Client, "get", fake_get)
    monkeypatch.setattr(Client, "post", fake_post)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Explainability"
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any("Output space: prediction" in item.value for item in app.caption)


def test_new_experiment_becomes_selected(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/experiments":
            return [{"id": "old"}, {"id": "new"}]
        if path.startswith("/v1/experiments/"):
            return {"id": path.rsplit("/", 1)[-1], "status": "running", "config": {"task_type": "classification"}, "result": None}
        raise AssertionError(path)
    monkeypatch.setattr(Client, "get", fake_get)
    monkeypatch.setattr(Client, "post", lambda self, path, payload=None, **kwargs: {"id": "new", "status": "queued"})
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Experiment Studio"
    for key, value in {"dataset_id": "dataset", "target_column": "target", "excluded_columns": [], "task_type": "classification", "profile_context": ("dataset", "target", (), "classification"), "profile": {"labels": ["no", "yes"]}, "selected_experiment": "old", "experiment_picker": "old"}.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["selected_experiment"] == "new"
