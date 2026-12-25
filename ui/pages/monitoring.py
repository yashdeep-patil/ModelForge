import streamlit as st
from ui.shared import call, heading

def render(client):
    heading("Operate / monitoring", "Operational overview", "Available request and workspace statistics from the application database.")
    data = call(lambda: client.get("/v1/overview"))
    if data is None:
        return
    a, b, c = st.columns(3)
    a.metric("Prediction requests", data["prediction_events"])
    b.metric("Mean inference time", f"{data['average_prediction_ms']:.1f} ms" if data["average_prediction_ms"] is not None else "—")
    c.metric("Experiments", data["experiments"])
    st.info("Drift monitoring is not available yet. This page shows only recorded operational statistics.")
