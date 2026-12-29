import pandas as pd
import altair as alt
import streamlit as st
from ui.shared import call, context_picker, dataset_labels, experiment_title, heading, pretty_algorithm


def render_tuning(tuning, metric, regression, default_score, holdout_score):
    st.subheader("Optuna optimization")
    trials = sorted(tuning.get("trials", []), key=lambda trial: trial["number"])
    states = {"COMPLETE": "Completed", "FAIL": "Failed", "PRUNED": "Pruned", "RUNNING": "Running", "WAITING": "Waiting"}

    def state_label(trial):
        state = trial["status"]
        return states.get(state, state.title())

    completed = [
        {"Trial": trial["number"], "CV score": trial["value"]}
        for trial in trials if trial["status"] == "COMPLETE" and trial.get("value") is not None
    ]
    scores = pd.DataFrame(completed)
    best = None
    if not scores.empty:
        scores["Best so far"] = scores["CV score"].cummin() if regression else scores["CV score"].cummax()
        best = scores["Best so far"].iloc[-1]

    for column, (label, value) in zip(st.columns(3), (
        ("Selected candidate · default CV", default_score),
        ("Best completed Optuna trial · CV", best),
        ("Frozen model · final holdout", holdout_score),
    )):
        column.metric(label, f"{value:.4f}" if value is not None else "Unavailable", help=metric)
    if best is None:
        st.info("No Optuna trial completed all development folds.")
    else:
        st.caption("Default configuration retained." if tuning.get("default_retained")
                   else "The tuned configuration was frozen for holdout evaluation.")
        base = alt.Chart(scores).encode(x=alt.X("Trial:Q", axis=alt.Axis(tickMinStep=1)))
        points = base.mark_circle(size=75, color="#087f78").encode(
            y=alt.Y("CV score:Q", title=f"Mean development {metric}", scale=alt.Scale(zero=False)),
            tooltip=["Trial:Q", alt.Tooltip("CV score:Q", format=".4f")],
        )
        best_line = base.mark_line(interpolate="step-after", color="#536a87", strokeDash=[4, 3]).encode(
            y=alt.Y("Best so far:Q", title=f"Mean development {metric}", scale=alt.Scale(zero=False))
        )
        st.altair_chart((best_line + points).properties(height=235).interactive(), width="stretch")
        st.caption("Points show completed trials. The dashed line tracks the best completed score so far.")
    if not trials:
        return
    st.dataframe(pd.DataFrame([
        {"Trial": trial["number"], "State": state_label(trial),
         "CV score": trial.get("value") if trial["status"] == "COMPLETE" else None,
         "Recorded folds": len(trial.get("folds") or []),
         "Details": trial.get("error") or trial.get("reason") or ""}
        for trial in trials
    ]), hide_index=True, width="stretch", column_config={
        "CV score": st.column_config.NumberColumn(format="%.4f"),
    })
    with st.expander("Trial parameters and fold metrics"):
        by_number = {trial["number"]: trial for trial in trials}
        number = st.selectbox("Trial", list(by_number), format_func=lambda number: f"Trial {number} · {state_label(by_number[number])}")
        trial = by_number[number]
        if trial.get("parameters"):
            st.dataframe(pd.DataFrame([
                {"Parameter": name, "Value": str(value) if value is not None else "None"}
                for name, value in trial["parameters"].items()
            ]), hide_index=True, width="stretch")
        else:
            st.caption("No parameters were recorded for this trial.")
        if trial.get("folds"):
            folds = pd.DataFrame(trial["folds"]).rename(columns={
                "fold": "Fold", "macro_f1": "Macro F1", "rmse": "RMSE", "fit_seconds": "Fit seconds"
            })
            folds["Fold"] += 1
            st.dataframe(folds, hide_index=True, width="stretch")
        else:
            st.caption("No fold metrics were recorded for this trial.")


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
        st.caption(f"{label} · Target: {target} · {task.title()} · Fixed 5-fold development cross-validation")
        options = ["logistic_regression", "random_forest", "xgboost"] if task == "classification" else ["ridge", "random_forest", "xgboost"]
        with st.form("experiment_configuration"):
            candidates = st.multiselect(
                "Candidate models", options, default=options, format_func=pretty_algorithm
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
    initial = call(lambda: client.get("/v1/experiments"))
    if initial is None:
        return
    polling = any(item.get("status") in {"queued", "running"} for item in initial)

    @st.fragment(run_every="3s" if polling else None)
    def live():
        experiments = call(lambda: client.get("/v1/experiments")) if polling else initial
        if experiments is None:
            return
        if polling and not any(item.get("status") in {"queued", "running"} for item in experiments):
            st.rerun()
        if not experiments:
            st.info("No experiments to show yet.")
            return
        ids = [item["id"] for item in experiments]
        labels = {item["id"]: f"{experiment_title(item)} · #{len(experiments) - index}" for index, item in enumerate(experiments)}
        selected = context_picker("Experiment", ids, labels, key="experiment_picker", context="selected_experiment")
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
        regression = item["config"]["task_type"] == "regression"
        objective = "rmse" if regression else "macro_f1"
        metric = "RMSE ↓" if regression else "Macro F1 ↑"
        candidates = dict(result.get("candidates", {}))
        if result.get("baseline"):
            candidates.setdefault("dummy", result["baseline"])
        rows = []
        for name, candidate in candidates.items():
            summary = candidate.get("metrics", {}).get(objective, {})
            role = "Baseline" if name == "dummy" else "Selected" if name == result.get("selected") else "Candidate"
            rows.append({"Model": pretty_algorithm(name), "Role": role,
                         "Status": candidate.get("status", "completed").title(), "CV mean": summary.get("mean"),
                         "CV std": summary.get("std"), "Fit seconds": sum(candidate.get("fit_seconds", []))})
        if rows:
            st.subheader(f"Default development CV · {metric}")
            frame = pd.DataFrame(rows).sort_values("CV mean", ascending=regression, na_position="last", kind="stable")
            frame = pd.concat([frame[frame["Role"] != "Baseline"], frame[frame["Role"] == "Baseline"]])
            valid = frame.loc[(frame["Status"] == "Completed") & frame["CV mean"].notna()].copy()
            if not valid.empty:
                deviation = valid["CV std"].astype(float).fillna(0)
                valid["low"] = valid["CV mean"] - deviation
                valid["high"] = valid["CV mean"] + deviation
                chart = alt.Chart(valid).encode(y=alt.Y("Model:N", sort=valid["Model"].tolist(), title=None, axis=alt.Axis(labelLimit=190)), tooltip=["Model:N", "Role:N", alt.Tooltip("CV mean:Q", format=".4f"), alt.Tooltip("CV std:Q", format=".4f"), alt.Tooltip("Fit seconds:Q", format=".2f")])
                bars = chart.mark_bar(height=22).encode(
                    x=alt.X("CV mean:Q", title=metric),
                    color=alt.Color("Role:N", scale=alt.Scale(domain=["Selected", "Candidate", "Baseline"],
                                                            range=["#087f78", "#6082a0", "#9da8b3"]), legend=None),
                )
                spread = chart.mark_rule(color="#243b53", strokeWidth=2).encode(x="low:Q", x2="high:Q")
                st.altair_chart((bars + spread).properties(height=max(180, 80 + len(valid) * 42)).interactive(bind_x=True, bind_y=False), use_container_width=True)
                st.caption("Bars show mean development CV scores. Lines show ±1 standard deviation.")
            st.dataframe(frame, hide_index=True, width="stretch", column_config={
                "CV mean": st.column_config.NumberColumn(format="%.4f"),
                "CV std": st.column_config.NumberColumn(format="%.4f"),
                "Fit seconds": st.column_config.NumberColumn(format="%.2f"),
            })
        holdout_score = (result.get("evaluation") or {}).get(objective)
        if result.get("tuning"):
            default_score = candidates.get(result.get("selected"), {}).get("metrics", {}).get(objective, {}).get("mean")
            render_tuning(result["tuning"], metric, regression, default_score, holdout_score)
        elif holdout_score is not None:
            st.metric("Frozen model · final holdout", f"{holdout_score:.4f}", help=metric)
        if holdout_score is not None:
            st.caption("Evaluation contains the full recorded holdout results. Development CV scores were used for model selection.")
    live()
