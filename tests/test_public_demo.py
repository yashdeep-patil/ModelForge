"""Review the Cloud entry point and exercise only disposable synthetic workflows."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from public_demo.engine import (
    BATCH_ROWS, DATASET_ROWS, PREDICTION_REQUESTS, TRAINING_ATTEMPTS,
    TUNING_TRIALS, ComputeGate, DemoLimit, DemoSession, synthetic_split,
)


@pytest.mark.parametrize("task", ("classification", "regression"))
def test_synthetic_demo_engine(task, tmp_path, monkeypatch):
    protected = tmp_path / "existing-runtime"
    protected.mkdir()
    marker = protected / "modelforge.db"
    marker.write_bytes(b"do not touch")
    monkeypatch.setenv("MODELFORGE_RUNTIME_ROOT", str(protected))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    gate = ComputeGate(cooldown=0)

    first, other = DemoSession(), DemoSession()
    run = first.train(task, tune=True, gate=gate)
    assert first.attempts == 1 and other.attempts == 0 and other.run is None
    assert run.task == task and len(run.development) + run.holdout_rows == DATASET_ROWS
    assert len(run.trials) == TUNING_TRIALS
    assert all(trial["status"] == "COMPLETE" for trial in run.trials)
    assert set(run.metrics) == ({"accuracy", "macro_f1", "roc_auc"} if task == "classification" else {"rmse", "mae", "r2"})

    _, split = synthetic_split(task)
    assert set(run.development["signal"]).isdisjoint(split.holdout["signal"])
    single = run.predict("Reference-like", batch=False)
    assert len(single["predictions"]) == 1
    if task == "classification":
        assert 0 <= single["predictions"][0]["positive_probability"] <= 1
    else:
        assert isinstance(single["predictions"][0], float)
    assert all(row["status"] == "insufficient_data" for row in run.monitoring()["features"])
    batch = run.predict("Shifted", batch=True)
    assert len(batch["predictions"]) == BATCH_ROWS
    assert any(row["status"] == "critical" for row in run.monitoring()["features"])
    assert all(set(counts) == {"rows", "missing", "bins"} for item in run.observations for counts in item.values())

    explanation = run.explain(gate)
    assert explanation["max_additivity_error"] < 1e-4
    assert explanation["output_space"] == ("log_odds" if task == "classification" else "prediction")
    assert {name for name, _ in explanation["features"]} == {"signal", "scale", "segment"}
    assert run.explain(gate) is explanation
    assert marker.read_bytes() == b"do not touch"
    assert list(tmp_path.iterdir()) == [protected]

    for _ in range(PREDICTION_REQUESTS - 2):
        run.predict("Reference-like", batch=False)
    with pytest.raises(DemoLimit, match="prediction limit"):
        run.predict("Reference-like", batch=False)
    with pytest.raises(ValueError, match="Unsupported synthetic"):
        run.predict("custom", batch=True)
    with pytest.raises(ValueError, match="Unsupported demo training"):
        first.train("custom", tune=True, gate=gate)


def test_compute_gate_and_session_limit():
    now = [0.0]
    gate = ComputeGate(clock=lambda: now[0])
    with gate.admit():
        with pytest.raises(DemoLimit, match="busy"):
            with gate.admit():
                pytest.fail("Concurrent work must be rejected")
    with pytest.raises(DemoLimit, match="Wait briefly"):
        with gate.admit():
            pytest.fail("A second operation must wait for cooldown")
    now[0] = 10
    with pytest.raises(RuntimeError, match="failed"):
        with gate.admit():
            raise RuntimeError("failed")
    now[0] = 20
    with gate.admit():
        pass
    with pytest.raises(DemoLimit, match="training limit"):
        DemoSession(attempts=TRAINING_ATTEMPTS).train("classification", tune=False, gate=ComputeGate())


def test_public_entrypoint_has_no_upload_or_registry_controls():
    entrypoint = Path(__file__).resolve().parents[1] / "public_demo" / "streamlit_app.py"
    first = AppTest.from_file(str(entrypoint), default_timeout=180).run()
    second = AppTest.from_file(str(entrypoint), default_timeout=180).run()
    assert not first.exception and not second.exception
    assert first.title[0].value == "ModelForge AutoML Demo"
    assert not first.get("file_uploader") and not first.text_input and not first.text_area
    assert {button.label for button in first.button} == {"Train synthetic model"}

    first.radio[0].set_value("regression").run()
    first.button[0].click().run()
    assert not first.exception
    assert first.session_state.mf24_session.run.task == "regression"
    assert any(item.value == "1 of 4 training attempts used" for item in first.caption)
    assert second.session_state.mf24_session.run is None
    assert {button.label for button in first.button} == {"Train synthetic model", "Compute SHAP", "Predict"}
    first.selectbox[0].set_value("Shifted").run()
    next(radio for radio in first.radio if radio.label == "Request size").set_value(f"Batch of {BATCH_ROWS}").run()
    next(button for button in first.button if button.label == "Predict").click().run()
    assert not first.exception
    assert len(first.session_state.mf24_session.run.latest["predictions"]) == BATCH_ROWS
    assert second.session_state.mf24_session.run is None
