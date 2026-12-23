import io

import pytest
import json

from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.predict import predict_batch
from modelforge.service import RunConfig, load_run_model, run_automl


def test_bounded_read_and_row_width():
    from modelforge.config import AppConfig
    class Guarded(io.BytesIO):
        def read(self, size=-1):
            assert size == 11
            return super().read(size)
    with pytest.raises(ValidationError, match="limit"):
        load_and_validate_csv(Guarded(b"x" * 100), target_column="target", config=AppConfig(max_csv_bytes=10))
    with pytest.raises(ValidationError, match="fields"):
        load_and_validate_csv(b"x,target\n1,a\n2,b,extra\n", target_column="target")


@pytest.mark.parametrize("tune", [False, True])
def test_arbitrary_csv_end_to_end(tmp_path, tune):
    rows = ["record_id,amount,group,outcome"] + [f"{i},{i},{'a' if i % 3 else 'b'},{'yes' if i % 2 else 'no'}" for i in range(80)]
    result = run_automl(("\n".join(rows) + "\n").encode(), target_column="outcome", excluded_columns=("record_id",), positive_class="yes", config=RunConfig(candidates=("logistic_regression",), tune=tune, tuning_trials=1, budget_seconds=120), run_root=tmp_path / "runs", model_root=tmp_path / "models")
    assert result["status"] == "completed"
    bundle = load_run_model(tmp_path / "models", result["model_id"])
    assert bundle["schema"]["feature_names"] == ["amount", "group"]
    prediction = predict_batch(bundle, [{"group": "unseen", "amount": 7}])
    assert prediction["positive_class"] == "yes"
    assert (tmp_path / "runs" / result["run_id"] / "folds.json").exists()


def test_conflicting_groups_after_exclusion_rejected(tmp_path):
    rows = ["id,feature,target"] + [f"{i},{i // 2},{'a' if i % 2 else 'b'}" for i in range(30)]
    with pytest.raises(ValidationError, match="conflicting"):
        run_automl(("\n".join(rows) + "\n").encode(), target_column="target", excluded_columns=("id",), positive_class="a", config=RunConfig(candidates=("logistic_regression",)), run_root=tmp_path / "runs", model_root=tmp_path / "models")


def test_tuning_falls_back_to_original_when_no_trial_completes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import modelforge.service as service
    monkeypatch.setattr(service, "optimize", lambda *args, **kwargs: (SimpleNamespace(trials=[]), 0.0))
    rows = ["value,target"] + [f"{i},{'yes' if i % 2 else 'no'}" for i in range(80)]
    result = run_automl(("\n".join(rows) + "\n").encode(), target_column="target", positive_class="yes", config=RunConfig(candidates=("logistic_regression",), tune=True, tuning_trials=1), run_root=tmp_path / "runs", model_root=tmp_path / "models")
    assert result["tuning"]["default_retained"] is True
    assert result["frozen"]["hyperparameters"] == {"C": 1.0, "class_weight": None}


def _simple_csv():
    return ("value,target\n" + "".join(f"{i},{'yes' if i % 2 else 'no'}\n" for i in range(80))).encode()


def test_invalid_configuration_rejected():
    from modelforge.config import AppConfig
    for kwargs in ({"max_rows": 0}, {"holdout_fraction": 1}, {"cv_folds": 1}, {"max_columns": 1.5}):
        with pytest.raises(ValueError):
            AppConfig(**kwargs)
    for kwargs in ({"budget_seconds": 0}, {"tuning_trials": 16}, {"tune": "yes"}):
        with pytest.raises(ValueError):
            RunConfig(**kwargs)


@pytest.mark.parametrize("failure", ["fit", "publication"])
def test_failure_status_is_persisted(tmp_path, monkeypatch, failure):
    import modelforge.service as service
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic " + failure + " failure")
    monkeypatch.setattr(service, "make_estimator_pipeline" if failure == "fit" else "publish_bundle", fail)
    with pytest.raises((ValidationError, RuntimeError)):
        run_automl(_simple_csv(), target_column="target", positive_class="yes", config=RunConfig(candidates=("logistic_regression",)), run_root=tmp_path / "runs", model_root=tmp_path / "models")
    report = json.loads(next((tmp_path / "runs").glob("*/run.json")).read_text())
    assert report["status"] == "failed"
    if failure == "fit":
        assert "synthetic fit failure" in report["candidates"]["logistic_regression"]["error"]
    else:
        assert "synthetic publication failure" in report["error"]
        assert not (tmp_path / "models").exists()


def test_unsupported_feature_groups_rejected_before_any_training(tmp_path, monkeypatch):
    import modelforge.service as service
    calls = []
    monkeypatch.setattr(service, "run_dummy_cross_validation", lambda *a, **k: calls.append("fit"))
    rows = ["id,feature,target"] + [f"{i},{i // 2},{'yes' if (i // 2) % 2 else 'no'}" for i in range(80)]
    with pytest.raises(ValidationError, match="group|leakage"):
        run_automl(("\n".join(rows) + "\n").encode(), target_column="target", excluded_columns=("id",), positive_class="yes", config=RunConfig(candidates=("logistic_regression",)), run_root=tmp_path / "runs", model_root=tmp_path / "models")
    assert calls == []


def test_holdout_is_excluded_from_all_fits(tmp_path, monkeypatch):
    import modelforge.service as service
    from modelforge.data import load_and_validate_csv
    from modelforge.split import split_dataset
    payload = _simple_csv()
    reserved = set(split_dataset(load_and_validate_csv(payload, target_column="target")).holdout["value"])
    original = service.make_estimator_pipeline
    observed = []
    def checked(features, model):
        assert set(features["value"]).isdisjoint(reserved)
        observed.append(len(features))
        return original(features, model)
    monkeypatch.setattr(service, "make_estimator_pipeline", checked)
    run_automl(payload, target_column="target", positive_class="yes", config=RunConfig(candidates=("logistic_regression",)), run_root=tmp_path / "runs", model_root=tmp_path / "models")
    assert len(observed) == 6
