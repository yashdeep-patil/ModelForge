import pandas as pd
import altair as alt
import streamlit as st
from ui.shared import call, heading, input_fields, select_model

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
            st.caption(f"Output space: {result['output_space']} · {result['sample_rows']} development rows · additivity error {result['max_additivity_error']:.2g}")
            frame = pd.DataFrame(result["features"]).sort_values("value", ascending=False).head(20)
            chart = alt.Chart(frame).mark_bar(color="#178b82").encode(y=alt.Y("name:N", sort="-x", title=None), x=alt.X("value:Q", title=f"Mean |SHAP| · {result['output_space']}"), tooltip=[alt.Tooltip("name:N", title="Feature"), alt.Tooltip("value:Q", title="Mean |SHAP|", format=".4f")]).properties(height=max(120, 28 * len(frame))).interactive(bind_x=True, bind_y=False)
            st.altair_chart(chart, use_container_width=True)
    with local_tab:
        st.caption("Enter one raw row. Values are sent to the API and are not stored as prediction events.")
        with st.form("explain-row"):
            row = input_fields(schema, "explain")
            submitted = st.form_submit_button("Explain this row")
        if submitted:
            with st.spinner("Computing local contributions…"):
                result = call(lambda: client.post(f"/v1/models/{model}/explain", {"rows": [row]}))
            if result:
                st.caption(f"Output space: {result['output_space']} · base value {result['base_value']:.4f}")
                st.metric("Explained model output", f"{result['model_output']:.4f}", help=f"Value in {result['output_space']} space")
                frame = pd.DataFrame(result["features"])
                frame["magnitude"] = frame["value"].abs()
                frame = frame.sort_values("magnitude", ascending=False).head(20)
                chart = alt.Chart(frame).mark_bar().encode(y=alt.Y("name:N", sort=frame["name"].tolist(), title=None), x=alt.X("value:Q", title=f"Contribution · {result['output_space']}"), color=alt.condition(alt.datum.value >= 0, alt.value("#178b82"), alt.value("#d27559")), tooltip=[alt.Tooltip("name:N", title="Feature"), alt.Tooltip("value:Q", title="Contribution", format="+.4f")]).properties(height=max(120, 28 * len(frame))).interactive(bind_x=True, bind_y=False)
                st.altair_chart(chart, use_container_width=True)
                st.caption("Teal increases the model output; coral decreases it. Base value plus contributions equals the explained output.")
                st.dataframe(frame.drop(columns="magnitude"), hide_index=True, use_container_width=True)
    st.warning("Attributions describe model behavior, not causation. Log-odds contributions are not probability changes.")
