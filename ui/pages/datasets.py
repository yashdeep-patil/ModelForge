import pandas as pd
import streamlit as st
from ui.shared import call, heading

def render(client):
    heading("Data / intelligence", "Understand your dataset", "Upload a CSV, define the target, then profile only the development partition.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"], help="UTF-8 CSV, up to 20 MB.")
    if uploaded and st.button("Upload dataset", type="primary"):
        if uploaded.size > 20 * 1024 * 1024:
            st.error("CSV exceeds the 20 MB upload limit.")
            result = None
        else:
            with st.spinner("Validating and uploading…"):
                result = call(lambda: client.post("/v1/datasets", files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")}))
        if result:
            st.session_state["dataset_id"] = result["id"]
            st.success("Dataset uploaded. Choose a target to reserve the holdout.")
    datasets = call(lambda: client.get("/v1/datasets"), [])
    if not datasets:
        st.info("Upload a dataset to configure its target and inspect development data.")
        return
    ids = [item["id"] for item in datasets]
    current = st.session_state.get("dataset_id")
    selected = st.selectbox("Dataset", ids, index=ids.index(current) if current in ids else 0, format_func=lambda x: x[:18])
    st.session_state["dataset_id"] = selected
    structure = call(lambda: client.get(f"/v1/datasets/{selected}/structure"))
    if not structure:
        return
    a, b = st.columns(2)
    a.metric("Rows uploaded", structure["rows"])
    b.metric("Columns", structure["column_count"])
    st.caption("Only structural metadata is shown before the split. Feature statistics below are development-only.")
    task = st.selectbox("Task type", ["classification", "regression"], key="task_type")
    target = st.selectbox("Target column", structure["columns"], key="target_column")
    excluded = st.multiselect("Exclude columns", [c for c in structure["columns"] if c != target], key="excluded_columns")
    if st.button("Validate and profile development data"):
        with st.spinner("Reserving holdout and profiling development rows…"):
            profile = call(lambda: client.post(f"/v1/datasets/{selected}/profile", {"target_column": target, "excluded_columns": excluded, "task_type": task}))
        if profile:
            st.session_state["profile"] = profile
            st.session_state["profile_context"] = (selected, target, tuple(excluded), task)
    profile = st.session_state.get("profile") if st.session_state.get("profile_context") == (selected, target, tuple(excluded), task) else None
    if profile:
        st.success("Validation complete. The holdout was reserved before feature profiling.")
        x, y, z = st.columns(3)
        x.metric("Development rows", profile["development_rows"])
        y.metric("Holdout rows reserved", profile["holdout_rows"])
        z.metric("Exact duplicates removed", profile["exact_duplicates_removed"])
        st.caption(f"Duplicate-feature rows in development: {profile['development_duplicate_feature_rows']} · Split {profile['split_hash'][:16]}")
        st.dataframe(pd.DataFrame(profile["features"]), hide_index=True, use_container_width=True)
