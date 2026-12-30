import altair as alt
import pandas as pd
import streamlit as st
from ui.shared import call, dataset_labels, heading


def plot_distribution(distribution):
    if not distribution["bins"]:
        st.info("No finite numeric values are available.")
        return
    frame = pd.DataFrame(distribution["bins"])
    if len(frame) == 1:
        st.caption(f"Constant value: {frame.iloc[0]['lower']:.6g}")
    frame["Bin"] = range(1, len(frame) + 1)
    chart = alt.Chart(frame).mark_bar(color="#178b82").encode(
        x=alt.X("Bin:O", title="Value range (hover for bounds)"),
        y=alt.Y("count:Q", title="Development rows"),
        tooltip=[alt.Tooltip("lower:Q", format=".6g"), alt.Tooltip("upper:Q", format=".6g"), "count:Q"],
    )
    st.altair_chart(chart.properties(height=230), width="stretch")
    st.caption(f"{distribution['observed']:,} finite development values.")


def render_intelligence(profile, target, task):
    data = profile["intelligence"]
    preview_tab, distributions_tab, correlation_tab = st.tabs(
        ["Development preview", "Distributions", "Correlations"]
    )
    with preview_tab:
        preview = data["preview"]
        st.caption(f"{len(preview['rows'])} sampled development rows. Preview shows up to 16 features plus the target. Long cells are shortened.")
        st.dataframe(pd.DataFrame(preview["rows"], columns=preview["columns"]), hide_index=True, width="stretch")
        st.subheader("Missing values and feature types")
        missing = pd.DataFrame(profile["features"]).rename(columns={
            "name": "Feature", "dtype": "Type", "missing": "Missing rows", "distinct": "Distinct values"
        })
        missing["Missing rate"] = missing["Missing rows"] / profile["development_rows"]
        st.dataframe(missing.sort_values("Missing rows", ascending=False, kind="stable"), hide_index=True,
                     width="stretch", column_config={"Missing rate": st.column_config.NumberColumn(format="percent")})
    with distributions_tab:
        st.subheader(f"Target distribution · {target}")
        if task == "classification":
            chart = alt.Chart(pd.DataFrame(data["target_distribution"])).mark_bar(color="#178b82").encode(
                y=alt.Y("label:N", title="Class", axis=alt.Axis(labelLimit=250)),
                x=alt.X("count:Q", title="Development rows"),
                tooltip=["label:N", "count:Q"],
            )
            st.altair_chart(chart.properties(height=130), width="stretch")
        else:
            plot_distribution(data["target_distribution"])
        numeric = data["numeric_distributions"]
        if numeric:
            feature = st.selectbox("Numeric feature", list(numeric))
            plot_distribution(numeric[feature])
        else:
            st.info("No numeric features are available for a distribution.")
    with correlation_tab:
        correlation = data["correlations"]
        columns = correlation["columns"]
        if len(columns) < 2:
            st.info("Pearson correlation needs at least two nonconstant numeric features.")
            return
        st.caption(
            f"Showing {len(columns)} of {correlation['eligible_features']} eligible features. "
            "Each estimate uses at least three paired finite values. Gray cells are unavailable."
        )
        frame = pd.DataFrame([
            {"Feature": x, "Compared with": y, "Correlation": correlation["values"][i][j]}
            for i, y in enumerate(columns) for j, x in enumerate(columns)
        ])
        chart = alt.Chart(frame).mark_rect().encode(
            x=alt.X("Feature:N", sort=columns, axis=alt.Axis(labelAngle=-40, labelLimit=155)),
            y=alt.Y("Compared with:N", sort=columns, axis=alt.Axis(labelLimit=170)),
            color=alt.condition("isValid(datum.Correlation)",
                                alt.Color("Correlation:Q", scale=alt.Scale(domain=[-1, 0, 1],
                                          range=["#bc6349", "#f9fafb", "#087f78"])),
                                alt.value("#d8e0e8")),
            tooltip=["Feature:N", "Compared with:N", alt.Tooltip("Correlation:Q", format=".3f")],
        )
        st.altair_chart(chart.properties(height=max(130, len(columns) * 31)), width="stretch")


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
            st.session_state.pop("dataset_picker", None)
            st.session_state.setdefault("dataset_names", {})[result["id"]] = uploaded.name
            st.session_state.pop("target_column", None)
            st.session_state.pop("excluded_columns", None)
            st.session_state.pop("task_type", None)
            st.session_state.pop("dataset_config_context", None)
            st.success("Dataset uploaded. Choose a target to reserve the holdout.")
    datasets = call(lambda: client.get("/v1/datasets"))
    if datasets is None:
        return
    if not datasets:
        st.info("Upload a dataset to configure its target and inspect development data.")
        return
    ids = [item["id"] for item in datasets]
    labels = dataset_labels(datasets)
    current = st.session_state.get("dataset_id")
    selected = st.selectbox("Dataset", ids, index=ids.index(current) if current in ids else 0, format_func=lambda x: labels[x], key="dataset_picker")
    if current and selected != current:
        st.session_state.pop("target_column", None)
        st.session_state.pop("excluded_columns", None)
        st.session_state.pop("task_type", None)
        st.session_state.pop("dataset_config_context", None)
    st.session_state["dataset_id"] = selected
    names = st.session_state.setdefault("dataset_names", {})
    with st.expander("Dataset details and display name"):
        display_name = st.text_input("Display name (this session)", value=names.get(selected, ""), placeholder=labels[selected], key=f"dataset-name-{selected}", help="Existing uploads do not retain filenames in the API. This optional label stays in the current dashboard session.")
        if display_name.strip():
            names[selected] = display_name.strip()
        else:
            names.pop(selected, None)
        st.code(selected)
    structure = call(lambda: client.get(f"/v1/datasets/{selected}/structure"))
    if not structure:
        return
    a, b = st.columns(2)
    a.metric("Rows uploaded", structure["rows"])
    b.metric("Columns", structure["column_count"])
    st.caption("Only structural metadata is shown before the split. Feature statistics below are development-only.")
    saved = st.session_state.get("dataset_config_context")
    if saved and saved[0] == selected:
        st.session_state.setdefault("target_column", saved[1])
        st.session_state.setdefault("excluded_columns", list(saved[2]))
        st.session_state.setdefault("task_type", saved[3])

    task = st.selectbox("Task type", ["classification", "regression"], key="task_type")
    target = st.selectbox("Target column", structure["columns"], index=None, placeholder="Select the column to predict", key="target_column")
    exclusions = st.session_state.get("excluded_columns", [])
    allowed = [column for column in exclusions if column in structure["columns"] and column != target]
    if exclusions != allowed:
        st.session_state["excluded_columns"] = allowed
    excluded = st.multiselect("Exclude columns", [c for c in structure["columns"] if c != target], key="excluded_columns")
    st.session_state["dataset_config_context"] = (
        selected, target, tuple(excluded), task
    )
    if not target:
        st.caption("Choose a target column to enable validation.")
    if st.button("Validate and profile development data", disabled=not target, type="primary"):
        if st.session_state.get("profile_context") == (selected, target, tuple(excluded), task):
            st.session_state.pop("profile", None)
            st.session_state.pop("profile_context", None)
        with st.spinner("Reserving holdout and profiling development rows…"):
            profile = call(lambda: client.post(f"/v1/datasets/{selected}/profile", {
                "target_column": target, "excluded_columns": excluded, "task_type": task,
                "include_intelligence": True,
            }))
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
        if profile.get("intelligence"):
            render_intelligence(profile, target, task)
        else:
            st.dataframe(pd.DataFrame(profile["features"]), hide_index=True, width="stretch")
