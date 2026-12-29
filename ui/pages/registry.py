import pandas as pd
import streamlit as st
from ui.shared import call, context_picker, heading, model_labels


def registry_label(name):
    return name.removeprefix("modelforge-").replace("-", " ").title()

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
    st.subheader("Candidate and champion")
    if aliases:
        st.dataframe(pd.DataFrame([
            {"Registry": registry_label(alias["registry_name"]), "Role": alias["alias"].title(),
             "Model": names.get(alias["model_id"], "Verified model"), "Version": alias["version"]}
            for alias in aliases
        ]), hide_index=True, width="stretch")
    else:
        st.info("No aliases have been assigned.")
    st.subheader("Verified versions")
    versions = sorted(versions, key=lambda version: (version["registry_name"], -int(version["registry_version"])))
    display = [{"Model": names.get(version["model_id"], "Verified model"), "Registry": registry_label(version["registry_name"]), "Version": version["registry_version"], "Role": ", ".join(role_map.get(version["model_id"], [])) or "Unassigned"} for version in versions]
    st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch")
    with st.expander("Technical identifiers and checksums"):
        st.dataframe(pd.DataFrame(versions), hide_index=True, use_container_width=True)
    st.subheader("Change an alias")
    by_id = {version["model_id"]: version for version in versions}
    labels = {
        model_id: f"{registry_label(version['registry_name'])} · v{version['registry_version']} · {names.get(model_id, model_id)}"
        for model_id, version in by_id.items()
    }
    chosen_id = context_picker("Version", list(by_id), labels, key="registry-model", context="selected_model")
    chosen = by_id[chosen_id]
    registry = chosen["registry_name"]
    actions = {"Set candidate": "candidate", "Promote to champion": "promote", "Roll back champion": "rollback"}
    action = st.selectbox("Action", list(actions))
    endpoint = actions[action]
    role = "candidate" if endpoint == "candidate" else "champion"
    current = next((alias for alias in aliases if alias["registry_name"] == registry and alias["alias"] == role), None)
    st.caption(f"{registry_label(registry)} {role} · current {'v' + current['version'] if current else 'unassigned'} · proposed v{chosen['registry_version']}")
    eligible = endpoint != "rollback" or (current is not None and int(chosen["registry_version"]) < int(current["version"]))
    if not eligible:
        st.warning("Rollback requires an earlier verified version in the same registry as the current champion.")
    current_id = current["model_id"] if current else ""
    confirmed = st.checkbox("I confirm this change to the local registry",
                            key=f"registry-confirm-{chosen_id}-{endpoint}-{current_id}", disabled=not eligible)
    if st.button("Apply registry change", type="primary", disabled=not (eligible and confirmed)):
        result = call(lambda: client.post(f"/v1/registry/{registry}/{endpoint}", {"model_id": chosen_id}))
        if result:
            st.session_state["registry_notice"] = f"{result['alias'].title()} now points to version {result['version']}."
            st.rerun()
