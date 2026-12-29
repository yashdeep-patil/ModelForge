import altair as alt
import streamlit as st
import pandas as pd
from ui.shared import call, heading, select_model

def render(client):
    heading("Operate / monitoring", "Model monitoring", "Prediction activity and feature drift against development-only reference distributions.")
    model = select_model(client, "monitoring-model")
    if not model:
        return
    data = call(lambda: client.get(f"/v1/monitoring/{model}"))
    if data is None:
        return
    stats = data["operational"]
    cols = st.columns(5)
    cols[0].metric("Requests", stats["requests"])
    cols[1].metric("Rows processed", stats["rows"])
    cols[2].metric("Errors", f"{stats['errors']} ({stats['error_rate']:.1%})")
    cols[3].metric("p50 inference", f"{stats['p50_ms']:.1f} ms" if stats["p50_ms"] is not None else "—")
    cols[4].metric("p95 inference", f"{stats['p95_ms']:.1f} ms" if stats["p95_ms"] is not None else "—")
    st.caption(f"Reference: {data['reference']['rows']} development rows. Minimum current sample: {data['drift']['min_samples']} rows.")
    st.warning(data["drift"]["limitations"] + " KS is a binned approximation.")
    features = data["drift"]["features"]
    if not features:
        st.info("No reference features are available.")
        return
    st.subheader("Feature drift")
    st.dataframe(pd.DataFrame([{key: item.get(key) for key in ("name", "kind", "status", "rows", "psi", "ks_binned", "reference_missing_rate", "missing_rate", "missing_rate_change", "unseen_rate")} for item in features]), hide_index=True, use_container_width=True)
    selected = st.selectbox("Feature distribution", [item["name"] for item in features])
    feature = next(item for item in features if item["name"] == selected)
    reference_total, current_total = sum(feature["reference_counts"]), sum(feature["current_counts"])
    distribution = pd.DataFrame({"bin": feature["bin_labels"], "Reference": [value / reference_total if reference_total else 0 for value in feature["reference_counts"]], "Current": [value / current_total if current_total else 0 for value in feature["current_counts"]]}).set_index("bin")
    st.bar_chart(distribution)
    if feature.get("cuts") is not None:
        st.caption(f"Numerical bin boundaries: {feature['cuts']}")
    st.subheader("Monitoring history")
    if data["history"]:
        st.dataframe(pd.DataFrame(data["history"]), hide_index=True, use_container_width=True)
        st.altair_chart(alt.Chart(pd.DataFrame(data["history"]).melt(id_vars="date", value_vars=['requests', 'rows', 'errors'], var_name="Metric", value_name="Count")).mark_line(point={'size': 80}).encode(x=alt.X("date:T", title="Date"), y=alt.Y("Count:Q", scale=alt.Scale(domainMin=0)), color="Metric:N", tooltip=["date:T", "Metric:N", "Count:Q"]).properties(height=320).interactive(), use_container_width=True)
        st.caption("Daily drift alerts use the aggregate observations persisted on that day.")
        st.altair_chart(alt.Chart(pd.DataFrame(data["history"]).melt(id_vars="date", value_vars=['warning_features', 'critical_features'], var_name="Metric", value_name="Count")).mark_line(point={'size': 80}).encode(x=alt.X("date:T", title="Date"), y=alt.Y("Count:Q", scale=alt.Scale(domainMin=0)), color="Metric:N", tooltip=["date:T", "Metric:N", "Count:Q"]).properties(height=320).interactive(), use_container_width=True)
    else:
        st.info("No prediction requests have been recorded for this model.")
