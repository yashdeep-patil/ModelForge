"""Network-free checks of the API client and dashboard overview."""
import httpx
import json
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from ui.client import APIError, Client
from ui.pages.evaluation import confusion_matrix_chart
from ui.pages.monitoring import distribution_chart, history_chart
from ui.pages.predictions import batch_rows, csv_template

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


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
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not app.exception
    assert [item.value for item in app.metric] == ["2", "3", "1", "4"]
    assert "A clearer view" in app.title[0].value


def test_synthetic_demo_is_explicitly_labelled(monkeypatch):
    monkeypatch.setenv("MODELFORGE_DEMO_MODE", "synthetic")
    def fake_get(self, path):
        return {"/ready": {"status": "ready"}, "/v1/services": {"api": "ready", "database": "ready", "mlflow": "ready"}, "/v1/overview": {"datasets": 0, "experiments": 0, "models": 0, "prediction_events": 0, "average_prediction_ms": None, "recent": []}, "/v1/benchmarks": []}[path]
    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.query_params["page"] = "Explainability"
    app.run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any("Output space: prediction" in item.value for item in app.caption)
    assert "cornerRadiusEnd" not in app.get("vega_lite_chart")[0].proto.spec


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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.query_params["page"] = "Model Registry"
    app.run()
    assert not app.exception
    assert any("could not be verified" in item.value for item in app.warning)
    assert not [button for button in app.button if button.key not in {"previous-page", "next-page"}]
    assert not app.checkbox
    assert not any(widget.label in {"Version", "Action"} for widget in app.selectbox)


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
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.query_params["page"] = page
    app.run()
    assert not app.exception
    assert app.get("vega_lite_chart")
    if page == "Experiment Studio":
        assert "cornerRadiusEnd" not in app.get("vega_lite_chart")[0].proto.spec
        assert json.loads(app.get("vega_lite_chart")[0].proto.spec)["height"] >= 180


def test_workflow_buttons_keep_dataset_configuration(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/datasets":
            return [{"id": "d1"}]
        if path.endswith("/structure"):
            return {"rows": 42, "column_count": 3, "columns": ["x", "unused", "target"]}
        if path == "/v1/experiments":
            return []
        raise AssertionError(path)

    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Dataset Intelligence"
    app.run()
    app.selectbox(key="task_type").select("regression").run()
    app.selectbox(key="target_column").select("target").run()
    app.multiselect(key="excluded_columns").set_value(["unused"]).run()
    app.button(key="next-page").click().run()
    assert app.title[0].value == "Train with confidence"
    app.button(key="previous-page").click().run()
    assert app.title[0].value == "Understand your dataset"
    assert app.selectbox(key="task_type").value == "regression"
    assert app.selectbox(key="target_column").value == "target"
    assert app.multiselect(key="excluded_columns").value == ["unused"]
    app.selectbox(key="target_column").select("unused").run()
    assert not app.exception
    assert app.multiselect(key="excluded_columns").value == []


def test_dataset_page_requests_and_renders_development_intelligence(monkeypatch):
    endpoints = {
        "/ready": {"status": "ready"}, "/v1/datasets": [{"id": "d1"}],
        "/v1/datasets/d1/structure": {"rows": 50, "column_count": 3, "columns": ["x", "y", "target"]},
    }
    monkeypatch.setattr(Client, "get", lambda self, path: endpoints[path])
    seen = []

    def post(self, path, payload):
        seen.append((path, payload))
        if len(seen) > 1:
            raise APIError("Holdout reservation could not be verified")
        return {
            "development_rows": 40, "holdout_rows": 10, "exact_duplicates_removed": 0,
            "development_duplicate_feature_rows": 0, "split_hash": "f" * 64, "labels": ["yes", "no"],
            "features": [{"name": "x", "dtype": "float64", "missing": 2, "distinct": 38}],
            "intelligence": {
                "preview": {"columns": ["x", "y", "target"], "rows": [[1, 2, "yes"]]},
                "numeric_distributions": {"x": {"observed": 38, "bins": [
                    {"lower": 0, "upper": 1, "count": 10}, {"lower": 1, "upper": 2, "count": 28},
                ]}},
                "target_distribution": [{"label": "yes", "count": 20}, {"label": "no", "count": 20}],
                "correlations": {"columns": ["x", "y"], "eligible_features": 2,
                                 "values": [[1, None], [None, 1]]},
            },
        }

    monkeypatch.setattr(Client, "post", post)
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Dataset Intelligence"
    app.run()
    app.selectbox(key="target_column").select("target").run()
    next(button for button in app.button if button.label.startswith("Validate and profile")).click().run()
    assert not app.exception
    assert seen == [("/v1/datasets/d1/profile", {"target_column": "target", "excluded_columns": [],
                                                "task_type": "classification", "include_intelligence": True})]
    assert app.dataframe[0].value.iloc[0].to_dict() == {"x": 1, "y": 2, "target": "yes"}
    assert app.dataframe[1].value.iloc[0]["Missing rate"] == .05
    assert len(app.get("vega_lite_chart")) == 3
    next(button for button in app.button if button.label.startswith("Validate and profile")).click().run()
    assert not app.dataframe
    app.button(key="next-page").click().run()
    assert not any(button.label == "Start experiment" for button in app.button)


def test_model_selection_carries_from_predictions_to_monitoring(monkeypatch):
    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/models":
            return [{"id": "model-a"}, {"id": "model-b"}]
        if path == "/v1/experiments":
            return []
        if path.endswith("/schema"):
            return {"feature_names": ["x"], "feature_kinds": [["x", "numeric"]]}
        if path.startswith("/v1/monitoring/"):
            raise APIError("No reference yet")
        raise AssertionError(path)

    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Predictions"
    app.run()
    app.selectbox(key="prediction-model").select("model-b").run()
    app.button(key="next-page").click().run()
    assert not app.exception
    assert app.selectbox(key="monitoring-model").value == "model-b"
    assert app.button(key="next-page").disabled
    app.selectbox(key="monitoring-model").select("model-a").run()
    app.button(key="previous-page").click().run()
    assert app.selectbox(key="prediction-model").value == "model-a"


def test_completed_experiment_context_follows_workflow(monkeypatch):
    experiments = [
        {"id": name, "status": "completed", "config": {"task_type": "classification"},
         "result": {"selected": "logistic_regression"}}
        for name in ("e1", "e2")
    ]

    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/experiments":
            return experiments
        return next(item for item in experiments if path.endswith(item["id"]))

    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Experiment Studio"
    app.run()
    app.selectbox(key="experiment_picker").select("e2").run()
    app.button(key="next-page").click().run()
    assert not app.exception
    assert app.selectbox(key="evaluation-experiment").value == "e2"


def test_evaluation_requires_explicit_selection_when_active_experiment_is_pending(monkeypatch):
    experiments = [
        {"id": "pending", "status": "running", "config": {"task_type": "regression"}},
        {"id": "finished", "status": "completed", "config": {"task_type": "regression"},
         "result": {"selected": "ridge"}},
    ]

    def fake_get(self, path):
        if path == "/ready":
            return {"status": "ready"}
        if path == "/v1/experiments":
            return experiments
        if path.endswith("/residual-plot"):
            return None
        return next(item for item in experiments if path.endswith(item["id"]))

    monkeypatch.setattr(Client, "get", fake_get)
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Experiment Studio"
    app.run()
    assert app.selectbox(key="experiment_picker").value == "pending"
    app.button(key="next-page").click().run()
    assert not app.exception
    assert app.selectbox(key="evaluation-experiment").value is None
    assert app.session_state["selected_experiment"] == "pending"
    assert not app.metric
    app.selectbox(key="evaluation-experiment").select("finished").run()
    assert not app.exception
    assert app.session_state["selected_experiment"] == "finished"
    assert any(metric.label == "RMSE" for metric in app.metric)


def test_optuna_history_distinguishes_complete_and_pruned_trials(monkeypatch):
    item = {
        "id": "e1", "status": "completed", "config": {"task_type": "regression"},
        "result": {
            "selected": "ridge",
            "candidates": {"ridge": {"status": "completed", "metrics": {"rmse": {"mean": 0.8}}}},
            "evaluation": {"rmse": 0.7},
            "tuning": {"default_retained": False, "trials": [
                {"number": 0, "status": "COMPLETE", "value": 0.75, "parameters": {"alpha": 0.1},
                 "folds": [{"fold": 0, "rmse": 0.74, "fit_seconds": 0.1}]},
                {"number": 1, "status": "PRUNED", "value": 0.01, "parameters": {"alpha": 1.0},
                 "folds": [{"fold": 0, "rmse": 0.01, "fit_seconds": 0.2}], "reason": "Time budget"},
                {"number": 2, "status": "FAIL", "value": None, "parameters": {}, "folds": []},
                {"number": 3, "status": "COMPLETE", "value": 0.72, "parameters": {"alpha": 0.2}, "folds": []},
            ]},
        },
    }
    endpoints = {"/ready": {"status": "ready"}, "/v1/experiments": [item], "/v1/experiments/e1": item}
    monkeypatch.setattr(Client, "get", lambda self, path: endpoints[path])
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Experiment Studio"
    app.run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["0.8000", "0.7200", "0.7000"]
    assert len(app.get("vega_lite_chart")) == 2
    summary = next(table.value for table in app.dataframe if "State" in table.value)
    assert summary["State"].tolist() == ["Completed", "Pruned", "Failed", "Completed"]
    assert summary["CV score"].isna().tolist() == [False, True, True, False]
    next(widget for widget in app.selectbox if widget.label == "Trial").select(1).run()
    assert any("Parameter" in table.value and table.value.iloc[0]["Value"] == "1.0" for table in app.dataframe)
    assert any("Fold" in table.value and table.value.iloc[0]["Fold"] == 1 for table in app.dataframe)


def test_confusion_matrix_uses_encoded_class_order_and_axes():
    chart = confusion_matrix_chart([[8, 2], [3, 7]], {"A positive": 1, "Z negative": 0})
    spec = chart.to_dict()
    assert spec["layer"][0]["encoding"]["x"]["field"] == "Predicted"
    assert spec["layer"][0]["encoding"]["y"]["field"] == "Actual"
    assert spec["layer"][0]["encoding"]["x"]["sort"] == ["Z negative", "A positive"]
    assert spec["layer"][1]["encoding"]["text"]["field"] == "Count"
    assert spec["datasets"][spec["data"]["name"]][2] == {
        "Actual": "A positive", "Predicted": "Z negative", "Count": 3,
    }


def test_monitoring_charts_show_one_day_and_keep_bins_grouped_in_boundary_order():
    history = history_chart([{"date": "2026-01-01", "requests": 1}], {"requests": "Requests"}, ["#087f78"]).to_dict()
    assert history["layer"][1]["mark"]["type"] == "circle"
    assert history["layer"][1]["encoding"]["y"]["scale"]["domainMin"] == 0
    assert history["layer"][1]["encoding"]["y"]["scale"]["domainMax"] > 1
    assert history["layer"][1]["encoding"]["x"]["axis"]["tickCount"] == {"interval": "day", "step": 1}
    assert history["layer"][1]["encoding"]["x"]["scale"]["domain"] == [
        "2025-12-31T00:00:00+00:00", "2026-01-02T00:00:00+00:00"
    ]
    assert history["params"][0]["select"]["encodings"] == ["x"]
    labels = [f"bin {i}" for i in range(1, 12)]
    feature = {"bin_labels": labels, "reference_counts": [3] * 11, "current_counts": [4] * 11}
    chart = distribution_chart(feature, show_current=True)
    encoding = chart.to_dict()["encoding"]
    assert encoding["x"]["sort"] == labels
    assert encoding["xOffset"]["field"] == "Cohort"
    assert encoding["y"]["stack"] is None
    assert distribution_chart(feature, show_current=False).data["Cohort"].unique().tolist() == ["Reference"]


@pytest.mark.parametrize(("task", "space", "log_odds"), [
    ("regression", "prediction", False),
    ("classification", "probability", False),
    ("classification", "log_odds", True),
])
def test_explanation_keeps_all_features_and_uses_output_specific_warning(monkeypatch, task, space, log_odds):
    endpoints = {
        "/ready": {"status": "ready"}, "/v1/models": [{"id": "m1"}], "/v1/experiments": [],
        "/v1/models/m1/schema": {"task_type": task, "feature_names": ["x"], "feature_kinds": [["x", "numeric"]]},
    }
    monkeypatch.setattr(Client, "get", lambda self, path: endpoints[path])
    names = [f"feature {i}" for i in range(25)]
    monkeypatch.setattr(Client, "post", lambda self, path, payload: {
        "output_space": space, "max_additivity_error": 1e-8, "sample_rows": 20,
        "features": [{"name": name, "value": i / 100} for i, name in enumerate(names)],
    })
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Explainability"
    app.run()
    next(button for button in app.button if button.label == "Compute global importance").click().run()
    assert not app.exception
    warning = app.warning[0].value
    assert "not causation" in warning
    assert ("Log-odds" in warning) == log_odds
    assert set(app.dataframe[0].value["Feature"]) == set(names)
    spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
    assert set(spec["encoding"]["y"]["sort"]) == set(names)


def test_batch_uses_feature_schema_and_keeps_missing_values():
    schema = {"feature_names": ["x", "code", "available"],
              "feature_kinds": [["x", "numeric"], ["code", "categorical"], ["available", "boolean"]]}
    assert batch_rows(b"code,available,x\n001,True,2.5\n,,\n", schema) == [
        {"code": "001", "available": True, "x": 2.5},
        {"code": None, "available": None, "x": None},
    ]
    assert batch_rows(b"code,available,x\nNA,True,2\nNULL,,\n", schema) == [
        {"code": "NA", "available": True, "x": 2.0},
        {"code": "NULL", "available": None, "x": None},
    ]
    with pytest.raises(ValueError, match="headers"):
        batch_rows(b"x,code,target\n1,001,0\n", schema)
    with pytest.raises(ValueError, match="1 and 100"):
        batch_rows(b"x,code,available\n" + b"1,001,False\n" * 101, schema)
    with pytest.raises(ValueError, match="Expected 3"):
        batch_rows(b"x,code,available\n1,001,False,extra\n", schema)
    with pytest.raises(ValueError, match="finite"):
        batch_rows(b"x,code,available\ninf,001,False\n", schema)


def test_prediction_template_keeps_exact_headers_and_omits_formula_headers():
    assert csv_template(["first", "with, comma", "last"]) == 'first,"with, comma",last\n'
    for header in ('=A1', ' +1+1', '@SUM(A1)', '\tfeature'):
        assert csv_template(["first", header]) is None


def test_registry_rollback_requires_earlier_version_and_fresh_confirmation(monkeypatch):
    versions = [
        {"model_id": f"m{i}", "registry_name": "modelforge-regression", "registry_version": str(i)}
        for i in (1, 2, 3)
    ]
    endpoints = {
        "/ready": {"status": "ready"}, "/v1/models": [{"id": f"m{i}"} for i in (1, 2, 3)],
        "/v1/experiments": [], "/v1/registry/versions": versions,
        "/v1/registry/aliases": [{"registry_name": "modelforge-regression", "alias": "champion",
                                 "model_id": "m2", "version": "2"}],
    }
    monkeypatch.setattr(Client, "get", lambda self, path: endpoints[path])
    posts = []

    def post(self, path, payload):
        posts.append((path, payload))
        return {"alias": "champion", "version": "1"}

    monkeypatch.setattr(Client, "post", post)
    app = AppTest.from_file(APP_PATH)
    app.query_params["page"] = "Model Registry"
    app.run()
    app.checkbox[0].check().run()
    next(widget for widget in app.selectbox if widget.label == "Action").select("Roll back champion").run()
    assert app.checkbox[0].disabled
    assert not posts
    app.selectbox(key="registry-model").select("m1").run()
    assert not app.checkbox[0].value
    app.checkbox[0].check().run()
    next(button for button in app.button if button.label == "Apply registry change").click().run()
    assert not app.exception
    assert posts == [("/v1/registry/modelforge-regression/rollback", {"model_id": "m1"})]
