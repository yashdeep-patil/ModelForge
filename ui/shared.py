"""Shared presentation helpers for the dashboard."""
from __future__ import annotations
import pandas as pd
import streamlit as st
from ui.client import APIError

STYLE = """
<style>
html,body,[class*="css"],.stApp { font-family: 'Segoe UI', sans-serif; }
.stApp { background: #f6f8fb; color: #13253b; }
[data-testid="stSidebar"] { background: #101e32; }
[data-testid="stSidebar"] * { color: #d9e5f5; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .55rem .7rem; border-radius: 9px; margin: .1rem 0; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: #243b53; font-weight: 700; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #1d3249; }
.block-container { padding-top: 2.8rem; padding-bottom: 2rem; max-width: 1380px; }
[data-testid="stHeader"] { background: #f6f8fb; }
button[data-testid="stExpandSidebarButton"] { color:#10213a; background:#fff; border:1px solid #c4d0de; }
footer { visibility: hidden; }
h1,h2,h3 { font-family: 'Segoe UI', sans-serif; letter-spacing: -.035em; color:#10213a; }
h1 { font-size: 2rem !important; }
[data-testid="stMetric"] { background:white; border:1px solid #e5eaf2; border-radius:14px; padding: 1rem 1.15rem; box-shadow: 0 3px 14px rgba(21,39,65,.035); }
[data-testid="stMetricLabel"] { color:#63758b; font-weight:600; }
[data-testid="stMetricValue"] { font-family:'Segoe UI',sans-serif; font-weight:700; color:#152a45; }
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] { min-width:0; }
[data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] > div {
    white-space:normal; overflow:visible; text-overflow:unset; overflow-wrap:anywhere;
}
[data-testid="stMetricValue"] { font-size:clamp(1.2rem, 2.6vw, 1.85rem); line-height:1.2; }
.eyebrow { color:#237d79; text-transform:uppercase; font-size:.72rem; font-weight:800; letter-spacing:.12em; }
.subtitle { color:#687b90; margin-top:-.7rem; margin-bottom:.8rem; }
.sidebar-brand { font-family:'Segoe UI',sans-serif; font-weight:800; font-size:1.35rem; letter-spacing:-.04em; color:white; }
.sidebar-caption { color:#91a7c1 !important; font-size:.8rem; margin-bottom:1.5rem; }
div.stButton > button[kind="primary"] { background:#087f78; border:0; color:white; }
div.stButton > button { border-radius:9px; font-weight:600; }
div.stButton > button:disabled { opacity: .42; }
[data-testid="stDataFrame"] { border:1px solid #e5eaf2; border-radius:10px; overflow:hidden; }
@media (max-width: 768px) {
    .block-container { padding:2.7rem 1rem 1.5rem; }
    [data-testid="stMetric"] { padding:.65rem .8rem; }
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) { flex-wrap:wrap; }
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {
        flex:1 1 9rem; min-width:0;
    }
}
</style>
"""

def heading(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)

def call(fn, fallback=None):
    try:
        return fn()
    except APIError as error:
        st.error(str(error))
        return fallback

def pretty_algorithm(value):
    return {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost", "ridge": "Ridge", "dummy": "Dummy baseline"}.get(value, str(value or "Model").replace("_", " ").title())

def short_date(value):
    if not value:
        return "date unavailable"
    try:
        return pd.Timestamp(value).strftime("%d %b %Y, %H:%M")
    except (ValueError, TypeError):
        return "date unavailable"

def dataset_labels(datasets):
    names = st.session_state.get("dataset_names", {})
    return {item["id"]: names.get(item["id"]) or f"Dataset {len(datasets) - index} · {short_date(item.get('created_at'))}" for index, item in enumerate(datasets)}

def experiment_title(item, *, show_date=True):
    result = item.get("result") or {}
    config = item.get("config") or {}
    algorithm = pretty_algorithm(result.get("selected")) if result.get("selected") else "Experiment"
    task = str(config.get("task_type", "task")).title()
    label = f"{algorithm} · {task}"
    return f"{label} · {short_date(item.get('created_at'))}" if show_date else label

def model_labels(client, models):
    experiments = call(lambda: client.get("/v1/experiments"), [])
    by_id = {item.get("id"): item for item in experiments}
    labels = {}
    for model in models:
        experiment = by_id.get(model.get("experiment_id"))
        name = experiment_title(experiment) if experiment else f"Model · {short_date(model.get('created_at'))}"
        version = model.get("registry_version")
        labels[model["id"]] = f"{name} · v{version}" if version else f"{name} · {model['id'][-8:]}"
    return labels


def context_picker(label, ids, labels, *, key, context, allow_fallback=True):
    """Keep the chosen ID separate from Streamlit's page-local widget state."""
    current = st.session_state.get(context)
    needs_selection = current is not None and current not in ids and not allow_fallback
    default = current if current in ids else None if needs_selection else ids[0]
    if st.session_state.get(key) != default:
        st.session_state[key] = default

    def remember_selection():
        chosen = st.session_state[key]
        if chosen is not None:
            st.session_state[context] = chosen

    selected = st.selectbox(label, ids, index=None if needs_selection else 0,
                            format_func=labels.__getitem__, key=key, on_change=remember_selection)
    if current is None:
        st.session_state[context] = selected
    return selected


def select_model(client, key):
    models = call(lambda: client.get("/v1/models"))
    if models is None:
        return None
    if not models:
        st.info("No models yet. Complete an experiment to create one.")
        return None
    ids = [item["id"] for item in models]
    labels = model_labels(client, models)
    selected = context_picker("Model", ids, labels, key=key, context="selected_model")
    with st.expander("Technical identifier"):
        st.code(selected)
    return selected

def input_fields(schema, prefix):
    row = {}
    fields = schema["feature_kinds"]
    for offset in range(0, len(fields), 2):
        columns = st.columns(2) if len(fields) - offset > 1 else [st.container()]
        for index, (column, (name, kind)) in enumerate(zip(columns, fields[offset:offset + 2]), offset):
            with column:
                key = f"{prefix}-{index}"
                if kind == "numeric":
                    value = st.number_input(name, value=None, format="%.8g", key=key)
                elif kind == "boolean":
                    value = st.selectbox(name, [False, True], index=None, key=key)
                else:
                    value = st.text_input(name, value=None, key=key)
                missing = st.checkbox(f"Mark {name} as missing", key=f"{key}-missing")
                row[name] = None if missing else value
    return row

def metrics_table(metrics):
    return pd.DataFrame([{"Metric": key.replace("_", " ").title(), "Value": value} for key, value in metrics.items() if isinstance(value, (int, float)) and not isinstance(value, bool)])
