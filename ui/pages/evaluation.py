import pandas as pd
import altair as alt
import streamlit as st
from ui.shared import call, experiment_title, heading, metrics_table, pretty_algorithm

def render(client):
    heading("Assess / evaluation", "Evaluate the frozen model", "Review the recorded holdout results and development baseline without rerunning evaluation.")
    items = call(lambda: client.get("/v1/experiments"), [])
    completed = [item for item in items if item["status"] == "completed" and item.get("result")]
    if not completed:
        st.info("Complete an experiment to see its evaluation.")
        return
    selected = st.selectbox("Completed experiment", completed, format_func=lambda item: f"{experiment_title(item)} · #{len(completed) - completed.index(item)}")
    result = selected["result"]
    evaluation = result.get("evaluation", {})
    st.caption(f"Selected model: {pretty_algorithm(result.get('selected'))} · Holdout evaluation is not used for selection")
    with st.expander("Experiment technical details"):
        st.code(f"Experiment: {selected['id']}\nModel: {result.get('model_id', 'unavailable')}")
    metric_names = ("accuracy", "macro_f1", "balanced_accuracy", "roc_auc") if selected["config"]["task_type"] == "classification" else ("rmse", "mae", "r2")
    columns = st.columns(len(metric_names))
    for column, name in zip(columns, metric_names):
        value = evaluation.get(name)
        column.metric(name.replace("_", " ").upper(), f"{value:.4f}" if isinstance(value, (int, float)) else "—")
    metrics = metrics_table(evaluation)
    if not metrics.empty:
        with st.expander("All recorded metrics"):
            st.dataframe(metrics, hide_index=True, use_container_width=True)
    if selected["config"]["task_type"] == "classification":
        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            if evaluation.get("confusion_matrix"):
                inverse = {int(code): str(label) for label, code in result.get("frozen", {}).get("label_mapping", {}).items()}
                labels = [inverse.get(0, "0"), inverse.get(1, "1")]
                matrix = evaluation["confusion_matrix"]
                points = pd.DataFrame([{"Actual": labels[i], "Predicted": labels[j], "Count": matrix[i][j]} for i in range(2) for j in range(2)])
                base = alt.Chart(points).encode(x=alt.X("Predicted:N", sort=labels), y=alt.Y("Actual:N", sort=labels))
                cells = base.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(scheme="tealblues")), tooltip=["Actual", "Predicted", "Count"])
                text = base.mark_text(fontSize=16, fontWeight="bold").encode(text="Count:Q", color=alt.condition(alt.datum.Count > max(max(row) for row in matrix) / 2, alt.value("white"), alt.value("#142b43")))
                st.altair_chart((cells + text).properties(height=230), use_container_width=True)
        with right:
            st.subheader("Calibration")
            curve = evaluation.get("calibration_curve", {})
            if curve.get("mean_predicted_probability"):
                data = pd.DataFrame({"Predicted probability": curve["mean_predicted_probability"], "Observed fraction": curve["fraction_positive"]})
                observed = alt.Chart(data).mark_line(point=True, color="#178b82").encode(x=alt.X("Predicted probability:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("Observed fraction:Q", scale=alt.Scale(domain=[0, 1])), tooltip=[alt.Tooltip("Predicted probability:Q", format=".3f"), alt.Tooltip("Observed fraction:Q", format=".3f")])
                ideal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#a8b8c8").encode(x="x:Q", y="y:Q")
                st.altair_chart((ideal + observed).properties(height=230).interactive(), use_container_width=True)
                st.caption("Dashed line represents perfect calibration.")
            else:
                st.info("Calibration points unavailable.")
        st.caption("ROC-AUC is shown above when recorded. A ROC curve is not stored for these runs.")
    else:
        st.subheader("Residual diagnostics")
        image = call(lambda: client.get(f"/v1/experiments/{selected['id']}/residual-plot"))
        if image:
            st.image(image, use_container_width=True)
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
