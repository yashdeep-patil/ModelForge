import pandas as pd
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
            st.bar_chart(frame.set_index("name"))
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
                frame = pd.DataFrame(result["features"]).set_index("name")
                st.bar_chart(frame)
                st.dataframe(frame, use_container_width=True)
    st.warning("Attributions describe model behavior, not causation. Log-odds contributions are not probability changes.")
