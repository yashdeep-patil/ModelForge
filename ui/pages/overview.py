import pandas as pd
import streamlit as st
from ui.shared import call, heading

def render(client):
    heading("Workspace / overview", "A clearer view of your ML work", "From a dataset to a verified model, all in one local workspace.")
    data = call(lambda: client.get("/v1/overview"))
    if data is None:
        st.info("Start the API to view workspace activity.")
        return
    cols = st.columns(4)
    for column, label, key in zip(cols, ("Datasets", "Experiments", "Models", "Prediction requests"), ("datasets", "experiments", "models", "prediction_events")):
        column.metric(label, data[key])
    st.write("")
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.subheader("Recent activity")
        if data["recent"]:
            st.dataframe(pd.DataFrame(data["recent"]), hide_index=True, use_container_width=True)
        else:
            st.info("No experiments yet. Upload a dataset to begin.")
    with right:
        st.subheader("Service health")
        services = call(lambda: client.get("/v1/services"))
        if services:
            for name in ("api", "database", "mlflow"):
                if services[name] == "ready":
                    st.success(f"{name.upper()} · ready")
                else:
                    st.warning(f"{name.upper()} · unavailable")
        st.caption("Training runs in a local background worker. Model versions are verified before inference.")
    st.divider()
    st.subheader("Recorded benchmarks")
    st.caption("Previously recorded holdout results. These are historical evidence, not live experiments.")
    benchmarks = call(lambda: client.get("/v1/benchmarks"), [])
    if benchmarks:
        st.dataframe(pd.DataFrame([{"Dataset": b["dataset"], "Algorithm": b["algorithm"], "Holdout rows": b["holdout_rows"], "Metric": "RMSE" if b["task_type"] == "regression" else "Macro F1", "Score": b["winner"].get("rmse" if b["task_type"] == "regression" else "macro_f1"), "Source": b["source"]} for b in benchmarks]), hide_index=True, use_container_width=True)
    else:
        st.info("Recorded benchmark reports are unavailable.")
