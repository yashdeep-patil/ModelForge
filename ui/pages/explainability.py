import pandas as pd
import altair as alt
import streamlit as st
from ui.shared import call, heading, input_fields, select_model


def render_attributions(result, *, signed, task):
    frame = pd.DataFrame(result["features"], columns=["name", "value"])
    if frame.empty:
        st.info("No feature attributions were returned.")
        return
    space = result["output_space"]
    positive = result.get("positive_class")
    positive_label = f" · positive class: {positive}" if positive is not None else ""
    st.caption(f"Output space: {space}{positive_label} · maximum additivity error: {result['max_additivity_error']:.2g}")
    warning = "Attributions describe model behavior, not causation."
    if task != "regression" and space == "log_odds":
        warning += " Log-odds contributions are not changes in probability."
    elif task != "regression" and space == "probability":
        warning += " The explained probabilities may be uncalibrated."
    st.warning(warning)

    frame = frame.loc[frame["value"].abs().sort_values(ascending=False, kind="stable").index]
    metric = "Contribution" if signed else "Mean |SHAP|"
    bars = alt.Chart(frame).mark_bar(size=18, color="#087f78").encode(
        y=alt.Y("name:N", sort=frame["name"].tolist(), title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("value:Q", title=f"{metric} · {space}"),
        tooltip=[alt.Tooltip("name:N", title="Feature"),
                 alt.Tooltip("value:Q", title=metric, format="+.4f" if signed else ".4f")],
    )
    if signed:
        bars = bars.encode(color=alt.condition(alt.datum.value >= 0, alt.value("#087f78"), alt.value("#bb583c")))
        zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#53677c").encode(x="zero:Q")
        bars = zero + bars
        st.caption("Teal increases output and coral decreases it. Base value plus signed contributions gives the explained output.")
    st.altair_chart(bars.properties(height=max(110, len(frame) * 25)).interactive(bind_x=True, bind_y=False),
                    width="stretch")
    with st.expander("Full feature names and values"):
        st.dataframe(frame.rename(columns={"name": "Feature", "value": metric}), hide_index=True, width="stretch")


def render(client):
    heading("Understand / explainability", "See what drives predictions", "Explain model behavior using bounded development samples and a verified fitted pipeline.")
    model = select_model(client, "explain-model")
    if not model:
        return
    schema = call(lambda: client.get(f"/v1/models/{model}/schema"))
    if not schema:
        return
    global_tab, local_tab = st.tabs(["Global importance", "Individual explanation"])
    with global_tab:
        st.caption("Mean absolute SHAP values are aggregated to original features. Background and samples come from development data only.")
        if st.button("Compute global importance"):
            with st.spinner("Computing bounded SHAP explanations…"):
                result = call(lambda: client.post(f"/v1/models/{model}/explain", {}))
            if result:
                st.session_state["global_explanation"] = (model, result)
        stored = st.session_state.get("global_explanation")
        if stored and stored[0] == model:
            result = stored[1]
            st.caption(f"{result['sample_rows']} development rows explained.")
            render_attributions(result, signed=False, task=schema.get("task_type"))
    with local_tab:
        st.caption("Enter one raw row. Values are sent to the API and are not stored as prediction events.")
        with st.form("explain-row"):
            row = input_fields(schema, f"explain-{model}")
            submitted = st.form_submit_button("Explain this row")
        if submitted:
            with st.spinner("Computing local contributions…"):
                result = call(lambda: client.post(f"/v1/models/{model}/explain", {"rows": [row]}))
            if result:
                base, output = st.columns(2)
                base.metric("Base value", f"{result['base_value']:.4f}")
                output.metric("Explained model output", f"{result['model_output']:.4f}")
                render_attributions(result, signed=True, task=schema.get("task_type"))
