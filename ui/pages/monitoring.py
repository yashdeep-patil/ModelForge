from math import ceil

import altair as alt
import streamlit as st
import pandas as pd
from ui.shared import call, heading, select_model


def history_chart(history, metrics, colors):
    frame = pd.DataFrame(history).rename(columns=metrics)
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    days = frame["date"]
    scale = alt.Scale(type="utc")
    if days.nunique() == 1:
        day = days.iloc[0]
        scale = alt.Scale(type="utc", domain=[
            (day - pd.Timedelta(days=1)).isoformat(), (day + pd.Timedelta(days=1)).isoformat()
        ])
    series = frame.melt(id_vars="date", value_vars=list(metrics.values()), var_name="Metric", value_name="Count")
    days_per_tick = max(1, ceil((days.max() - days.min()).days / 7))
    count_limit = max(1, ceil(series["Count"].max() * 1.12))
    base = alt.Chart(series).encode(
        x=alt.X("date:T", title="Date (UTC)", scale=scale,
                axis=alt.Axis(format="%d %b", tickCount=alt.TimeIntervalStep(interval="day", step=days_per_tick))),
        y=alt.Y("Count:Q", scale=alt.Scale(domainMin=0, domainMax=count_limit),
                axis=alt.Axis(format="d", tickCount=min(6, count_limit + 1), tickMinStep=1)),
        color=alt.Color("Metric:N", scale=alt.Scale(domain=list(metrics.values()), range=colors),
                        legend=alt.Legend(title=None, orient="bottom", columns=2)),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%Y-%m-%d", timeUnit="utcyearmonthdate"),
                 "Metric:N", "Count:Q"],
    )
    return (base.mark_line() + base.mark_circle(size=76, opacity=.9)).properties(height=245).interactive(bind_y=False)


def distribution_chart(feature, show_current):
    labels = list(feature["bin_labels"])
    if len(labels) != len(set(labels)):
        labels = [f"{label} (bin {index})" for index, label in enumerate(labels, start=1)]
    counts = {"Reference": feature["reference_counts"]}
    if show_current:
        counts["Current"] = feature["current_counts"]
    records = []
    for cohort, values in counts.items():
        total = sum(values)
        if total:
            records.extend(
                {"Bin": label, "Cohort": cohort, "Share": value / total, "Count": value}
                for label, value in zip(labels, values, strict=True)
            )
    if not records:
        return None
    return alt.Chart(pd.DataFrame(records)).mark_bar().encode(
        x=alt.X("Bin:N", sort=labels, axis=alt.Axis(labelAngle=-30, labelLimit=145)),
        xOffset=alt.XOffset("Cohort:N", sort=["Reference", "Current"]),
        y=alt.Y("Share:Q", title="Share of observed values", stack=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%")),
        color=alt.Color("Cohort:N", scale=alt.Scale(domain=list(counts), range=["#627a99", "#087f78"][:len(counts)])),
        tooltip=["Bin:N", "Cohort:N", "Count:Q", alt.Tooltip("Share:Q", format=".1%")],
    ).properties(height=250)


def render(client):
    heading("Operate / monitoring", "Model monitoring", "Prediction activity and feature drift against development-only reference distributions.")
    model = select_model(client, "monitoring-model")
    if not model:
        return
    data = call(lambda: client.get(f"/v1/monitoring/{model}"))
    if data is None:
        return
    stats = data["operational"]
    requests, rows, errors = st.columns(3)
    requests.metric("Requests", stats["requests"])
    rows.metric("Rows processed", stats["rows"])
    errors.metric("Errors", stats["errors"], help=f"{stats['error_rate']:.1%} of requests")
    if stats["p50_ms"] is not None and stats["p95_ms"] is not None:
        st.caption(f"Successful request latency · median {stats['p50_ms']:.1f} ms · p95 {stats['p95_ms']:.1f} ms")
    else:
        st.caption("Latency is available after the first successful request.")
    st.caption(f"Reference: {data['reference']['rows']} development rows. Minimum current sample: {data['drift']['min_samples']} rows.")
    st.warning(data["drift"]["limitations"] + " KS is a binned approximation.")
    st.subheader("Monitoring history")
    history = data["history"]
    if history:
        st.altair_chart(history_chart(history, {"requests": "Requests", "rows": "Rows processed", "errors": "Errors"},
                                      ["#627a99", "#087f78", "#b53f3a"]), width="stretch")
        alerts = {"warning_features": "Warning", "critical_features": "Critical"}
        if all("insufficient_features" in day for day in history):
            alerts["insufficient_features"] = "Insufficient data"
        st.altair_chart(history_chart(history, alerts, ["#9b5700", "#b53f3a", "#627a99"][:len(alerts)]),
                        width="stretch")
        st.caption("Daily drift states use each day’s aggregate observations.")
        with st.expander("Daily counts"):
            st.dataframe(pd.DataFrame(history), hide_index=True, width="stretch")
    else:
        st.info("No prediction requests have been recorded for this model.")
    features = data["drift"]["features"]
    if not features:
        st.info("No reference features are available.")
        return
    st.subheader("Feature drift")
    headings = {"name": "Feature", "kind": "Type", "status": "Severity", "rows": "Current rows",
                "psi": "PSI", "ks_binned": "Approx. KS", "reference_missing_rate": "Reference missing",
                "missing_rate": "Current missing", "missing_rate_change": "Missing-rate change", "unseen_rate": "Unseen rate"}
    frame = pd.DataFrame([{key: item.get(key) for key in headings} for item in features]).rename(columns=headings)
    frame["Severity"] = frame["Severity"].str.replace("_", " ").str.capitalize()
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        "PSI": st.column_config.NumberColumn(format="%.3f"),
        "Approx. KS": st.column_config.NumberColumn(format="%.3f"),
        **{name: st.column_config.NumberColumn(format="percent") for name in
           ("Reference missing", "Current missing", "Missing-rate change", "Unseen rate")},
    })
    selected = st.selectbox("Feature distribution", [item["name"] for item in features])
    feature = next(item for item in features if item["name"] == selected)
    severity_message = {"critical": st.error, "warning": st.warning, "normal": st.success,
                        "insufficient_data": st.info}
    status = feature["status"]
    severity_message[status](f"{selected} · {status.replace('_', ' ').capitalize()}")
    required = data["drift"]["min_samples"]
    show_current = (status != "insufficient_data" and sum(feature["current_counts"]) >= required
                    and sum(feature["reference_counts"]) >= required)
    if not show_current:
        st.caption(f"Distribution comparison needs at least {required} observed values in each cohort.")
    chart = distribution_chart(feature, show_current)
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    if feature.get("cuts") is not None:
        with st.expander("Numeric bin boundaries"):
            st.write(feature["cuts"] or "One bin covers all observed values.")
