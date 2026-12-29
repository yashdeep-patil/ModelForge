"""Network-free checks of the API client and dashboard overview."""
import httpx
import json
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


def test_synthetic_demo_is_explicitly_labelled(monkeypatch):
    monkeypatch.setenv("MODELFORGE_DEMO_MODE", "synthetic")
    def fake_get(self, path):
        return {"/ready": {"status": "ready"}, "/v1/services": {"api": "ready", "database": "ready", "mlflow": "ready"}, "/v1/overview": {"datasets": 0, "experiments": 0, "models": 0, "prediction_events": 0, "average_prediction_ms": None, "recent": []}, "/v1/benchmarks": []}[path]
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert any("Synthetic demo workspace" in item.value for item in app.info)


def test_monitoring_page_displays_api_statistics(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/models":
            return [{"id": "test-model", "experiment_id": "experiment", "created_at": "2026-01-01"}]
        if path == "/v1/experiments":
            return []
        if path == "/v1/monitoring/test-model":
            return {"reference": {"rows": 50}, "operational": {"requests": 3, "rows": 31, "errors": 1, "error_rate": 1 / 3, "p50_ms": 2., "p95_ms": 4.}, "drift": {"min_samples": 30, "limitations": "Drift is not accuracy.", "features": [{"name": "x", "kind": "numeric", "status": "critical", "rows": 31, "psi": .5, "ks_binned": .4, "missing_rate": 0., "unseen_rate": None, "reference_counts": [20, 30], "current_counts": [0, 31], "bin_labels": ["bin 1", "bin 2"], "cuts": [2.]}]}, "history": [{"date": "2026-01-01", "requests": 3, "rows": 31, "errors": 1, "warning_features": 0, "critical_features": 1}]}
        return []
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Monitoring"
    app.run()
    assert not app.exception
    assert [item.value for item in app.metric][:2] == ["3", "31"]
    assert any("Drift is not accuracy" in item.value for item in app.warning)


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
        if path == "/v1/experiments":
            return []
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
    assert "cornerRadiusEnd" not in app.get("arrow_vega_lite_chart")[0].proto.spec


def test_new_experiment_becomes_selected(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/experiments":
            return [{"id": "old"}, {"id": "new"}]
        if path == "/v1/datasets":
            return [{"id": "dataset", "created_at": "2026-01-01T00:00:00"}]
        if path.startswith("/v1/experiments/"):
            return {"id": path.rsplit("/", 1)[-1], "status": "running", "config": {"task_type": "classification"}, "result": None}
        raise AssertionError(path)
    monkeypatch.setattr(Client, "get", fake_get)
    submitted = []

    def fake_post(self, path, payload=None, **kwargs):
        submitted.append(payload)
        return {"id": "new", "status": "queued"}

    monkeypatch.setattr(Client, "post", fake_post)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Experiment Studio"
    for key, value in {"dataset_id": "dataset", "target_column": "target", "excluded_columns": [], "task_type": "classification", "dataset_config_context": ("dataset", "target", (), "classification"), "profile_context": ("dataset", "target", (), "classification"), "profile": {"labels": ["no", "yes"]}, "selected_experiment": "old", "experiment_picker": "old"}.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    next(w for w in app.checkbox if w.label == "Enable bounded Optuna tuning").set_value(True)
    next(w for w in app.number_input if w.label == "Maximum trials").set_value(7)
    next(w for w in app.button if w.label == "Start experiment").click().run()
    assert submitted[-1]["tune"] is True
    assert submitted[-1]["tuning_trials"] == 7
    assert not app.exception
    assert app.session_state["selected_experiment"] == "new"


def test_target_requires_explicit_selection(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/datasets":
            return [{"id": "data-1", "created_at": "2026-01-01T00:00:00"}]
        if path.endswith("/structure"):
            return {"rows": 40, "column_count": 3, "columns": ["id", "feature", "target"]}
        raise AssertionError(path)
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Dataset Intelligence"
    app.run()
    assert not app.exception
    target = next(widget for widget in app.selectbox if widget.label == "Target column")
    assert target.value is None
    assert next(button for button in app.button if button.label == "Validate and profile development data").disabled
    target.select("target").run()
    assert not next(button for button in app.button if button.label == "Validate and profile development data").disabled


def test_target_is_cleared_when_switching_datasets(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/datasets":
            return [{"id": "data-1", "created_at": "2026-01-02"}, {"id": "data-2", "created_at": "2026-01-01"}]
        if path.endswith("/structure"):
            return {"rows": 40, "column_count": 2, "columns": ["id", "target"]}
        raise AssertionError(path)
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Dataset Intelligence"
    app.run()
    next(widget for widget in app.selectbox if widget.label == "Target column").select("target").run()
    next(widget for widget in app.selectbox if widget.label == "Dataset").select("data-2").run()
    assert not app.exception
    assert next(widget for widget in app.selectbox if widget.label == "Target column").value is None


def test_prediction_displays_probability_for_predicted_class(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/models":
            return [{"id": "model-1"}]
        if path == "/v1/experiments":
            return []
        if path.endswith("/schema"):
            return {"feature_names": ["x"], "feature_kinds": [["x", "numeric"]], "task_type": "classification"}
        raise AssertionError(path)
    monkeypatch.setattr(Client, "get", fake_get)
    monkeypatch.setattr(Client, "post", lambda self, path, payload=None, **kwargs: {"predictions": [{"label": "no", "positive_probability": 0.2}], "positive_class": "yes", "duration_ms": 3.0})
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Predictions"
    app.run()
    next(button for button in app.button if button.label == "Predict").click().run()
    assert not app.exception
    assert {metric.label: metric.value for metric in app.metric}["Predicted class probability"] == "80.0%"


def test_registry_unavailable_does_not_show_alias_actions(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/registry/versions":
            return [{"model_id": "m1", "registry_name": "modelforge-regression", "registry_version": "1"}]
        if path == "/v1/registry/aliases":
            raise APIError("Registry aliases require reconciliation")
        raise AssertionError(path)
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = "Model Registry"
    app.run()
    assert not app.exception
    assert any("could not be verified" in item.value for item in app.warning)
    assert not app.button


@pytest.mark.parametrize("page", ["Experiment Studio", "Evaluation"])
def test_comparison_and_evaluation_charts_render(monkeypatch, page):
    result = {"selected": "logistic_regression", "model_id": "m1", "frozen": {"label_mapping": {"no": 0, "yes": 1}}, "candidates": {"logistic_regression": {"status": "completed", "metrics": {"macro_f1": {"mean": 0.8, "std": 0.05}}, "fit_seconds": [0.2]}}, "baseline": {"metrics": {"macro_f1": {"mean": 0.4, "std": 0.02}}}, "evaluation": {"accuracy": 0.8, "macro_f1": 0.78, "balanced_accuracy": 0.8, "roc_auc": 0.85, "confusion_matrix": [[4, 1], [1, 4]], "calibration_curve": {"mean_predicted_probability": [0.2, 0.8], "fraction_positive": [0.1, 0.9]}}}
    experiment = {"id": "e1", "dataset_id": "d1", "created_at": "2026-01-01T12:00:00", "status": "completed", "config": {"task_type": "classification"}, "result": result}
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/experiments":
            return [experiment]
        if path == "/v1/experiments/e1":
            return experiment
        raise AssertionError(path)
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.query_params["page"] = page
    app.run()
    assert not app.exception
    assert app.get("arrow_vega_lite_chart")
    if page == "Experiment Studio":
        assert "cornerRadiusEnd" not in app.get("arrow_vega_lite_chart")[0].proto.spec
        assert json.loads(app.get("arrow_vega_lite_chart")[0].proto.spec)["height"] >= 180
