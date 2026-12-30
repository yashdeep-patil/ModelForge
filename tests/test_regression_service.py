import numpy as np
import pytest

from modelforge.data import ValidationError
from modelforge.explain import explain
from modelforge.predict import predict_batch
from modelforge.service import RunConfig, load_run_model, run_automl


def test_regression_end_to_end_and_explain(tmp_path):
    rows = ["id,value,kind,target"] + [f"{i},{i},{'a' if i % 2 else 'b'},{i * 2.5 + (i % 2)}" for i in range(60)]
    report = run_automl(("\n".join(rows) + "\n").encode(), target_column="target", excluded_columns=("id",), config=RunConfig(task_type="regression", candidates=("ridge",), tune=True, tuning_trials=1, budget_seconds=120), run_root=tmp_path / "runs", model_root=tmp_path / "models")
    assert report["status"] == "completed" and "rmse" in report["evaluation"]
    assert {"residual_mean", "residual_std"} <= report["evaluation"].keys()
    diagnostic = tmp_path / "runs" / report["run_id"] / "regression_diagnostics.png"
    assert diagnostic.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    bundle = load_run_model(tmp_path / "models", report["model_id"])
    assert bundle["schema"]["task_type"] == "regression"
    assert isinstance(predict_batch(bundle, [{"value": 10, "kind": "unseen"}])["predictions"][0], float)
    import pandas as pd
    sample = pd.DataFrame({"value": [1., 2., 3.], "kind": ["a", "b", "a"]})
    explanation = explain(bundle, sample, sample)
    assert explanation["output_space"] == "prediction" and explanation["max_additivity_error"] < 1e-4


def test_duplicate_regression_features_rejected(tmp_path):
    rows = ["id,feature,target"] + [f"{i},{i // 2},{i * 0.5}" for i in range(40)]
    with pytest.raises(ValidationError, match="Duplicate feature"):
        run_automl(("\n".join(rows) + "\n").encode(), target_column="target", excluded_columns=("id",), config=RunConfig(task_type="regression", candidates=("ridge",)), run_root=tmp_path / "runs", model_root=tmp_path / "models")


def test_regression_tuning_falls_back_when_no_trial_completes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import modelforge.service as service
    monkeypatch.setattr(service, "optimize_regression", lambda *args, **kwargs: (SimpleNamespace(trials=[]), 0.0))
    rows = ["value,target"] + [f"{i},{i * 2.0}" for i in range(40)]
    result = run_automl(("\n".join(rows) + "\n").encode(), target_column="target", config=RunConfig(task_type="regression", candidates=("ridge",), tune=True), run_root=tmp_path / "runs", model_root=tmp_path / "models")
    assert result["tuning"]["default_retained"] and result["frozen"]["hyperparameters"] == {"alpha": 1.0}


@pytest.mark.parametrize("name", ["ridge", "random_forest", "xgboost"])
def test_regression_explanations_add_up(name):
    import pandas as pd
    from modelforge.models import make_regressor
    from modelforge.preprocess import infer_feature_schema, make_estimator_pipeline
    x = pd.DataFrame({"value": np.arange(12, dtype=float), "kind": ["a", "b"] * 6})
    parameters = {"n_estimators": 4, "max_depth": 2} if name != "ridge" else {}
    pipeline = make_estimator_pipeline(x, make_regressor(name, parameters)).fit(x, np.arange(12, dtype=float))
    schema = infer_feature_schema(x)
    bundle = {"pipeline": pipeline, "schema": {"task_type": "regression", "feature_names": schema.feature_names, "feature_kinds": schema.feature_kinds}}
    result = explain(bundle, x, x.iloc[:3])
    assert result["output_space"] == "prediction" and result["max_additivity_error"] < 1e-4
