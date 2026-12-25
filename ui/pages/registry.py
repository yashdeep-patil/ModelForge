import pandas as pd
import streamlit as st
from ui.shared import call, heading

def render(client):
    heading("Govern / model registry", "Manage model versions", "Review verified versions and explicitly choose which model is candidate or champion.")
    notice = st.session_state.pop("registry_notice", None)
    if notice:
        st.success(notice)
    versions = call(lambda: client.get("/v1/registry/versions"))
    if versions is None:
        return
    if not versions:
        st.info("No registered versions yet. Complete an experiment to publish one.")
        return
    aliases = call(lambda: client.get("/v1/registry/aliases"), [])
    st.subheader("Current aliases")
    if aliases:
        st.dataframe(pd.DataFrame(aliases), hide_index=True, use_container_width=True)
    else:
        st.info("No aliases have been assigned.")
    st.subheader("Verified versions")
    st.dataframe(pd.DataFrame(versions), hide_index=True, use_container_width=True)
    chosen = st.selectbox("Version", versions, format_func=lambda x: f"{x['registry_name']} · v{x['registry_version']} · {x['model_id'][:16]}")
    action = st.selectbox("Action", ["Set candidate", "Promote to champion", "Roll back champion"])
    confirmed = st.checkbox("I confirm this change to the local registry")
    if st.button("Apply registry change", type="primary", disabled=not confirmed):
        endpoint = {"Set candidate": "candidate", "Promote to champion": "promote", "Roll back champion": "rollback"}[action]
        result = call(lambda: client.post(f"/v1/registry/{chosen['registry_name']}/{endpoint}", {"model_id": chosen["model_id"]}))
        if result:
            st.session_state["registry_notice"] = f"{result['alias'].title()} now points to version {result['version']}."
            st.rerun()
