import pandas as pd
import streamlit as st
from ui.shared import call, heading, metrics_table

def render(client):
    heading("Assess / evaluation", "Evaluate the frozen model", "Review the recorded holdout results and development baseline without rerunning evaluation.")
    items = call(lambda: client.get("/v1/experiments"), [])
    completed = [item for item in items if item["status"] == "completed" and item.get("result")]
    if not completed:
        st.info("Complete an experiment to see its evaluation.")
        return
    selected = st.selectbox("Completed experiment", completed, format_func=lambda x: f"{x['id'][:18]} · {x['config']['task_type']}")
    result = selected["result"]
    evaluation = result.get("evaluation", {})
    st.caption(f"Selected model: {result.get('selected', '—')} · Holdout evaluation is not used for selection")
    metrics = metrics_table(evaluation)
    if not metrics.empty:
        st.dataframe(metrics, hide_index=True, use_container_width=True)
    if selected["config"]["task_type"] == "classification":
        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            if evaluation.get("confusion_matrix"):
                inverse = {int(code): str(label) for label, code in result.get("frozen", {}).get("label_mapping", {}).items()}
                labels = [inverse.get(0, "0"), inverse.get(1, "1")]
                st.dataframe(pd.DataFrame(evaluation["confusion_matrix"], index=[f"Actual {value}" for value in labels], columns=[f"Predicted {value}" for value in labels]), use_container_width=True)
        with right:
            st.subheader("Calibration")
            curve = evaluation.get("calibration_curve", {})
            if curve.get("mean_predicted_probability"):
                st.line_chart(pd.DataFrame({"Predicted probability": curve["mean_predicted_probability"], "Observed fraction": curve["fraction_positive"]}).set_index("Predicted probability"))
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
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            if result.get("tuning") and not result["tuning"].get("default_retained", True):
                st.caption("The selected configuration was tuned; the candidate row shows its default configuration's CV score.")
        else:
            st.info("Comparable development baseline metrics were not recorded.")
    else:
        st.info("No baseline metrics were recorded for this run.")
