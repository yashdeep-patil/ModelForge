import pandas as pd
import altair as alt
import streamlit as st
from ui.shared import call, dataset_labels, experiment_title, heading, pretty_algorithm

def render(client):
    heading("Build / experiment studio", "Train with confidence", "Compare candidates on the same development folds, then evaluate the frozen selection once.")
    context = st.session_state.get("profile_context")
    profile = st.session_state.get("profile")
    if not context or not profile or context != st.session_state.get("dataset_config_context"):
        st.info("Validate a dataset in Dataset Intelligence before starting an experiment.")
    else:
        dataset, target, excluded, task = context
        dataset_items = call(lambda: client.get("/v1/datasets"), [])
        label = dataset_labels(dataset_items).get(dataset, "Selected dataset")
        st.caption(f"{label} · Target: {target} · {task.title()} · 5 development folds")
        options = ["logistic_regression", "random_forest", "xgboost"] if task == "classification" else ["ridge", "random_forest", "xgboost"]
        with st.form("experiment_configuration"):
            candidates = st.multiselect(
                "Candidate models", options, default=options
            )
            positive = st.selectbox(
                "Positive class", profile["labels"]
            ) if task == "classification" else None

            tune = st.checkbox("Enable bounded Optuna tuning")

            a, b = st.columns(2)
            trials = a.number_input(
                "Maximum trials",
                min_value=1, max_value=15, value=5
            )
            budget = b.number_input(
                "Soft training budget (seconds)",
                min_value=1, max_value=3600, value=600
            )

            st.caption("Trials are used only when tuning is enabled.")

            submitted = st.form_submit_button(
                "Start experiment", type="primary"
            )

        if submitted and not candidates:
            st.error("Select at least one candidate model.")

        if submitted and candidates:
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
        labels = {item["id"]: f"{experiment_title(item)} · #{len(experiments) - index}" for index, item in enumerate(experiments)}
        current = st.session_state.get("selected_experiment")
        selected = st.selectbox("Experiment", ids, index=ids.index(current) if current in ids else 0, format_func=lambda x: labels[x], key="experiment_picker")
        st.session_state["selected_experiment"] = selected
        item = call(lambda: client.get(f"/v1/experiments/{selected}"))
        if not item:
            return
        with st.expander("Experiment identifiers"):
            st.code(f"Experiment: {item['id']}\nDataset: {item.get('dataset_id', 'unavailable')}")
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
            rows.append({"Model": pretty_algorithm(name), "Status": candidate["status"], "CV mean": summary.get("mean"), "CV std": summary.get("std"), "Fit seconds": sum(candidate.get("fit_seconds", []))})
        if rows:
            metric = "macro F1 ↑" if item["config"]["task_type"] == "classification" else "RMSE ↓"
            st.subheader(f"Development leaderboard · {metric}")
            frame = pd.DataFrame(rows).sort_values("CV mean", ascending=item["config"]["task_type"] == "regression", na_position="last")
            valid = frame.loc[(frame["Status"] == "completed") & frame["CV mean"].notna()].copy()
            if not valid.empty:
                valid["low"] = valid["CV mean"] - valid["CV std"].fillna(0)
                valid["high"] = valid["CV mean"] + valid["CV std"].fillna(0)
                chart = alt.Chart(valid).encode(y=alt.Y("Model:N", sort=valid["Model"].tolist(), title=None), tooltip=["Model:N", alt.Tooltip("CV mean:Q", format=".4f"), alt.Tooltip("CV std:Q", format=".4f"), alt.Tooltip("Fit seconds:Q", format=".2f")])
                bars = chart.mark_bar(color="#178b82", height=22).encode(x=alt.X("CV mean:Q", title=metric))
                spread = chart.mark_rule(color="#243b53", strokeWidth=2).encode(x="low:Q", x2="high:Q")
                st.altair_chart((bars + spread).properties(height=max(180, 80 + len(valid) * 42)).interactive(bind_x=True, bind_y=False), use_container_width=True)
                st.caption("Bars show mean development CV scores; lines show ±1 standard deviation. Hover for fit time.")
            st.dataframe(frame, hide_index=True, use_container_width=True)
        if result.get("tuning"):
            st.subheader("Optimization trials")
            st.caption("Development CV scores are selection estimates, not unbiased generalization estimates.")
            st.dataframe(pd.DataFrame(result["tuning"]["trials"]), hide_index=True, use_container_width=True)
    live()
