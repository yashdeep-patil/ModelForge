import pandas as pd
import altair as alt
import streamlit as st
from ui.shared import call, context_picker, experiment_title, heading, metrics_table, pretty_algorithm


def confusion_matrix_chart(matrix, label_mapping):
    inverse = {int(code): str(label) for label, code in label_mapping.items()}
    labels = [inverse.get(index, str(index)) for index in range(len(matrix))]
    points = pd.DataFrame([
        {"Actual": labels[i], "Predicted": labels[j], "Count": count}
        for i, row in enumerate(matrix) for j, count in enumerate(row)
    ])
    base = alt.Chart(points).encode(
        x=alt.X("Predicted:N", sort=labels, title="Predicted class", axis=alt.Axis(labelAngle=0, labelLimit=140)),
        y=alt.Y("Actual:N", sort=labels, title="Actual class", axis=alt.Axis(labelLimit=140)),
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Count:Q", scale=alt.Scale(scheme="tealblues"), legend=None),
        tooltip=["Actual:N", "Predicted:N", "Count:Q"],
    )
    text = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text="Count:Q",
        color=alt.condition(alt.datum.Count > points["Count"].max() / 2,
                            alt.value("white"), alt.value("#142b43")),
    )
    return (cells + text).properties(height=235)


def render(client):
    heading("Assess / evaluation", "Evaluate the frozen model", "Review the recorded holdout results and development baseline without rerunning evaluation.")
    items = call(lambda: client.get("/v1/experiments"))
    if items is None:
        return
    completed = [item for item in items if item["status"] == "completed" and item.get("result")]
    if not completed:
        st.info("Complete an experiment to see its evaluation.")
        return
    by_id = {item["id"]: item for item in completed}
    labels = {item["id"]: f"{experiment_title(item)} · #{len(completed) - index}" for index, item in enumerate(completed)}
    selected_id = context_picker("Completed experiment", list(by_id), labels,
                                 key="evaluation-experiment", context="selected_experiment", allow_fallback=False)
    if selected_id is None:
        st.info("The selected experiment has no completed evaluation. Choose a completed experiment to view its results.")
        return
    selected = by_id[selected_id]
    result = selected["result"]
    evaluation = result.get("evaluation", {})
    st.caption(f"Selected model: {pretty_algorithm(result.get('selected'))} · Holdout evaluation is not used for selection")
    with st.expander("Experiment technical details"):
        st.code(f"Experiment: {selected['id']}\nModel: {result.get('model_id', 'unavailable')}")
    classification = selected["config"]["task_type"] == "classification"
    primary = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "balanced_accuracy": "Balanced accuracy", "roc_auc": "ROC AUC"} if classification else {"rmse": "RMSE", "mae": "MAE", "r2": "R²"}
    st.subheader("Final holdout")
    if not evaluation:
        st.info("No final holdout metrics were recorded for this experiment.")
    for column, (name, label) in zip(st.columns(len(primary)), primary.items()):
        value = evaluation.get(name)
        column.metric(label, f"{value:.4f}" if isinstance(value, (int, float)) else "—")
    metrics = metrics_table(evaluation)
    if not metrics.empty:
        with st.expander("All recorded metrics"):
            st.dataframe(metrics, hide_index=True, use_container_width=True)
    if classification:
        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            if evaluation.get("confusion_matrix"):
                mapping = (result.get("frozen") or {}).get("label_mapping", {})
                st.altair_chart(confusion_matrix_chart(evaluation["confusion_matrix"], mapping), width="stretch")
                if any(len(str(label)) > 14 for label in mapping):
                    st.caption("Hover over a cell for the full class labels and count.")
            else:
                st.info("No confusion matrix was recorded.")
        with right:
            st.subheader("Calibration")
            curve = evaluation.get("calibration_curve", {})
            if curve.get("mean_predicted_probability"):
                x, y = "Mean predicted probability", "Observed positive rate"
                data = pd.DataFrame({x: curve["mean_predicted_probability"], y: curve["fraction_positive"]})
                base = alt.Chart().encode(
                    x=alt.X(f"{x}:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
                    y=alt.Y(f"{y}:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
                )
                observed = base.mark_line(point={"size": 66, "filled": True}, color="#087f78").encode(
                    tooltip=[alt.Tooltip(f"{x}:Q", format=".1%"), alt.Tooltip(f"{y}:Q", format=".1%")]
                ).properties(data=data)
                ideal = base.mark_line(strokeDash=[4, 4], color="#697e92").properties(data=pd.DataFrame({x: [0, 1], y: [0, 1]}))
                st.altair_chart((ideal + observed).properties(height=235), width="stretch")
                positive = (result.get("frozen") or {}).get("positive_class")
                if positive is not None:
                    st.caption(f"Positive class: {positive}")
                st.caption("Each point represents a populated holdout probability bin. The dashed diagonal is perfect calibration.")
            else:
                st.info("Calibration points unavailable.")
    else:
        st.subheader("Residual diagnostics")
        image = call(lambda: client.get(f"/v1/experiments/{selected['id']}/residual-plot"))
        if image:
            with st.expander("Recorded holdout diagnostic plots", expanded=True):
                st.image(image, caption="Residual = actual − predicted. The horizontal zero line marks an exact prediction.", width="content")
    st.divider()
    st.subheader("Development baseline")
    baseline = result.get("baseline") or result.get("candidates", {}).get("dummy")
    if baseline:
        st.caption("Dummy baseline on development CV folds; this is not a holdout baseline comparison.")
        objective = "macro_f1" if selected["config"]["task_type"] == "classification" else "rmse"
        chosen = result.get("candidates", {}).get(result.get("selected"), {})
        rows = []
        for label, record in (("Dummy baseline", baseline), ("Selected default candidate", chosen)):
            metric = record.get("metrics", {}).get(objective, {})
            if metric:
                rows.append({"Model": label, "Metric": objective, "CV mean": metric.get("mean"), "CV std": metric.get("std")})
        if rows:
            comparison = pd.DataFrame(rows)
            chart = alt.Chart(comparison).mark_bar(color="#178b82", height=26).encode(x=alt.X("CV mean:Q", title=f"Mean development {objective}"), y=alt.Y("Model:N", sort=None, title=None), tooltip=["Model", alt.Tooltip("CV mean:Q", format=".4f"), alt.Tooltip("CV std:Q", format=".4f")]).properties(height=180)
            st.altair_chart(chart, use_container_width=True)
            st.dataframe(comparison, hide_index=True, use_container_width=True)
            if result.get("tuning") and not result["tuning"].get("default_retained", True):
                st.caption("The selected configuration was tuned; the candidate row shows its default configuration's CV score.")
        else:
            st.info("Comparable development baseline metrics were not recorded.")
    else:
        st.info("No baseline metrics were recorded for this run.")
