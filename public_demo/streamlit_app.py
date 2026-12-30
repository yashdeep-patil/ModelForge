"""Streamlit Community Cloud entry point for the synthetic ModelForge demo."""
import logging
from pathlib import Path
import sys

import streamlit as st

def main():
    st.set_page_config(page_title="ModelForge | AutoML and MLOps Demo", layout="wide")
    st.set_option("client.showErrorDetails", "none")

    # Community Cloud runs the checkout without installing the full-stack package.
    root = Path(__file__).resolve().parents[1]
    for source in (root, root / "src"):
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
    from public_demo.engine import (
        BATCH_ROWS, DATASET_ROWS, PREDICTION_REQUESTS, SCENARIOS,
        SHAP_SAMPLES, TRAINING_ATTEMPTS, DemoLimit, DemoSession, synthetic_split,
    )
    from ui.pages.explainability import render_attributions
    from ui.shared import pretty_algorithm

    def attempt(operation, message):
        try:
            with st.spinner(message):
                operation()
        except DemoLimit as error:
            st.warning(str(error))
        except Exception as error:
            logging.getLogger(__name__).warning("Synthetic demo operation failed (%s)", type(error).__name__)
            st.error("The demo could not complete this operation.")
        else:
            st.rerun()

    st.title("ModelForge AutoML Demo")
    st.markdown(
        "Explore tabular classification and regression with synthetic data, "
        "Optuna tuning, SHAP explanations, and feature drift."
    )
    st.info("Synthetic demonstration. Results and models are temporary and scoped to this browser session.")
    if "mf24_session" not in st.session_state:
        st.session_state.mf24_session = DemoSession()
    session = st.session_state.mf24_session
    previews = st.session_state.setdefault("mf24_previews", {})

    with st.sidebar:
        st.header("Experiment settings")
        task = st.radio("Task for the next run", ("classification", "regression"), format_func=str.capitalize)
        tune = st.checkbox("Try up to two Optuna trials")
        st.caption(f"{session.attempts} of {TRAINING_ATTEMPTS} training attempts used")

    dataset_tab, experiment_tab, shap_tab, prediction_tab, monitoring_tab = st.tabs(
        ("Synthetic dataset", "Experiment and evaluation", "Explainability", "Predictions", "Monitoring")
    )
    with dataset_tab:
        st.caption(f"{DATASET_ROWS} generated rows. Only the development partition is shown.")
        with st.expander("Preview development rows"):
            if task not in previews:
                _, split = synthetic_split(task)
                previews[task] = split.development.head(10).copy()
            st.dataframe(previews[task], hide_index=True)

    with experiment_tab:
        if st.button("Train synthetic model", type="primary", disabled=session.attempts >= TRAINING_ATTEMPTS):
            attempt(lambda: session.train(task, tune=tune), "Training on development folds…")
        run = session.run
        if run is None:
            st.info("Train a synthetic model to see the frozen holdout metrics.")
        else:
            st.subheader(f"{run.task.capitalize()} · {pretty_algorithm(run.algorithm)}")
            st.caption(f"Final synthetic holdout · {run.holdout_rows} rows")
            columns = st.columns(len(run.metrics))
            for column, (name, value) in zip(columns, run.metrics.items()):
                column.metric(name.replace("_", " ").upper(), f"{value:.4f}")
            if run.trials:
                st.dataframe(run.trials, hide_index=True)

    if run is None:
        for tab in (shap_tab, prediction_tab, monitoring_tab):
            with tab:
                st.caption("Train a model in this session to continue.")
        return

    with shap_tab:
        st.caption(f"Mean absolute SHAP across {SHAP_SAMPLES} development rows.")
        if st.button("Compute SHAP", disabled=run.explanation_attempted):
            attempt(run.explain, "Computing bounded SHAP attributions…")
        if run.explanation:
            render_attributions(run.explanation, signed=False, task=run.task)

    with prediction_tab:
        st.caption(f"Use the server-generated synthetic presets for the current {run.task} model.")
        scenario = st.selectbox("Prediction scenario", list(SCENARIOS))
        size = st.radio("Request size", ("Single row", f"Batch of {BATCH_ROWS}"), horizontal=True)
        if st.button("Predict", disabled=len(run.observations) >= PREDICTION_REQUESTS):
            attempt(lambda: run.predict(scenario, batch=size != "Single row"), "Running predictions…")
        if run.latest:
            rows = run.latest["predictions"]
            st.dataframe(rows if run.task == "classification" else {"Prediction": rows}, hide_index=True)
        st.caption(f"{len(run.observations)} of {PREDICTION_REQUESTS} prediction requests used for this model")

    with monitoring_tab:
        monitoring = run.monitoring()
        st.caption(
            f"Per-feature drift starts at {monitoring['min_samples']} usable prediction rows. "
            "A shifted batch demonstrates drift without measuring accuracy loss."
        )
        st.dataframe([
            {"Feature": item["name"], "Rows": item["rows"], "Status": item["status"].replace("_", " "),
             "PSI": item["psi"], "Binned KS": item["ks_binned"]}
            for item in monitoring["features"]
        ], hide_index=True)


if __name__ == "__main__":
    main()
