import pandas as pd
import streamlit as st
from ui.shared import call, heading, model_labels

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
    aliases = call(lambda: client.get("/v1/registry/aliases"))
    if aliases is None:
        st.warning("Registry aliases could not be verified; resolve the service error before changing versions.")
        return
    models = call(lambda: client.get("/v1/models"), [])
    names = model_labels(client, models)
    role_map = {}
    for alias in aliases:
        role_map.setdefault(alias["model_id"], []).append(alias["alias"].title())
    st.subheader("Current aliases")
    if aliases:
        cards = st.columns(len(aliases))
        for column, alias in zip(cards, aliases):
            column.metric(alias["alias"].title(), f"Version {alias['version']}", help=names.get(alias["model_id"], "Verified model"))
            column.caption(names.get(alias["model_id"], "Verified model"))
    else:
        st.info("No aliases have been assigned.")
    st.subheader("Verified versions")
    display = [{"Model": names.get(version["model_id"], "Verified model"), "Registry": version["registry_name"].replace("modelforge-", "").title(), "Version": version["registry_version"], "Role": ", ".join(role_map.get(version["model_id"], [])) or "—"} for version in versions]
    st.dataframe(pd.DataFrame(display), hide_index=True, use_container_width=True)
    with st.expander("Technical identifiers and checksums"):
        st.dataframe(pd.DataFrame(versions), hide_index=True, use_container_width=True)
    chosen = st.selectbox("Version", versions, format_func=lambda x: f"{names.get(x['model_id'], 'Verified model')} · v{x['registry_version']}")
    action = st.selectbox("Action", ["Set candidate", "Promote to champion", "Roll back champion"])
    confirmed = st.checkbox("I confirm this change to the local registry")
    if st.button("Apply registry change", type="primary", disabled=not confirmed):
        endpoint = {"Set candidate": "candidate", "Promote to champion": "promote", "Roll back champion": "rollback"}[action]
        result = call(lambda: client.post(f"/v1/registry/{chosen['registry_name']}/{endpoint}", {"model_id": chosen["model_id"]}))
        if result:
            st.session_state["registry_notice"] = f"{result['alias'].title()} now points to version {result['version']}."
            st.rerun()
