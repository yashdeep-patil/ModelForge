import pandas as pd
import streamlit as st
from ui.shared import call, heading

def render(client):
    heading("Build / experiment studio", "Train with confidence", "Compare candidates on the same development folds, then evaluate the frozen selection once.")
    context = st.session_state.get("profile_context")
    profile = st.session_state.get("profile")
    if not context or not profile or context != (st.session_state.get("dataset_id"), st.session_state.get("target_column"), tuple(st.session_state.get("excluded_columns", [])), st.session_state.get("task_type")):
        st.info("Validate a dataset in Dataset Intelligence before starting an experiment.")
    else:
        dataset, target, excluded, task = context
        st.caption(f"Dataset {dataset[:18]} · Target {target} · {task.title()} · 5 development folds")
        options = ["logistic_regression", "random_forest", "xgboost"] if task == "classification" else ["ridge", "random_forest", "xgboost"]
        candidates = st.multiselect("Candidate models", options, default=options)
        positive = st.selectbox("Positive class", profile["labels"]) if task == "classification" else None
        tune = st.checkbox("Enable bounded Optuna tuning")
        a, b = st.columns(2)
        trials = a.number_input("Maximum trials", min_value=1, max_value=15, value=3, disabled=not tune)
        budget = b.number_input("Soft training budget (seconds)", min_value=1, max_value=3600, value=600)
        if st.button("Start experiment", type="primary", disabled=not candidates):
            payload = {"dataset_id": dataset, "target_column": target, "excluded_columns": list(excluded), "task_type": task, "positive_class": positive, "candidates": candidates, "tune": tune, "tuning_trials": trials, "budget_seconds": budget}
            result = call(lambda: client.post("/v1/experiments", payload))
            if result:
                st.session_state["selected_experiment"] = result["id"]
                st.session_state.pop("experiment_picker", None)
                st.success("Experiment accepted. Status refreshes automatically.")
    st.divider()
    initial = call(lambda: client.get("/v1/experiments"), [])
    polling = any(item.get("status") in {"queued", "running"} for item in initial)
    @st.fragment(run_every="3s" if polling else None)
    def live():
        experiments = call(lambda: client.get("/v1/experiments"), [])
        if polling and not any(item.get("status") in {"queued", "running"} for item in experiments):
            st.rerun()
        if not experiments:
            st.info("No experiments to show yet.")
            return
        ids = [item["id"] for item in experiments]
        current = st.session_state.get("selected_experiment")
        selected = st.selectbox("Experiment", ids, index=ids.index(current) if current in ids else 0, format_func=lambda x: x[:18], key="experiment_picker")
        st.session_state["selected_experiment"] = selected
        item = call(lambda: client.get(f"/v1/experiments/{selected}"))
        if not item:
            return
        if item["status"] in {"queued", "running"}:
            st.info(f"{item['status'].title()} · checking again in 3 seconds")
        elif item["status"] == "completed":
            st.success("Completed · final configuration frozen before holdout evaluation")
        else:
            st.error(f"{item['status'].title()}: {item.get('error') or 'No further details'}")
        result = item.get("result") or {}
        rows = []
        for name, candidate in result.get("candidates", {}).items():
            metric = "macro_f1" if item["config"]["task_type"] == "classification" else "rmse"
            summary = candidate.get("metrics", {}).get(metric, {})
            rows.append({"Model": name, "Status": candidate["status"], "CV mean": summary.get("mean"), "CV std": summary.get("std"), "Fit seconds": sum(candidate.get("fit_seconds", []))})
        if rows:
            metric = "macro F1 ↑" if item["config"]["task_type"] == "classification" else "RMSE ↓"
            st.subheader(f"Development leaderboard · {metric}")
            frame = pd.DataFrame(rows).sort_values("CV mean", ascending=item["config"]["task_type"] == "regression", na_position="last")
            st.dataframe(frame, hide_index=True, use_container_width=True)
        if result.get("tuning"):
            st.subheader("Optimization trials")
            st.caption("Development CV scores are selection estimates, not unbiased generalization estimates.")
            st.dataframe(pd.DataFrame(result["tuning"]["trials"]), hide_index=True, use_container_width=True)
    live()
