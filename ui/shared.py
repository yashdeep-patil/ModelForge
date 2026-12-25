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
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
h1,h2,h3 { font-family: 'Segoe UI', sans-serif; letter-spacing: -.035em; color:#10213a; }
h1 { font-size: 2rem !important; }
[data-testid="stMetric"] { background:white; border:1px solid #e5eaf2; border-radius:14px; padding: 1rem 1.15rem; box-shadow: 0 3px 14px rgba(21,39,65,.035); }
[data-testid="stMetricLabel"] { color:#63758b; font-weight:600; }
[data-testid="stMetricValue"] { font-family:'Segoe UI',sans-serif; font-weight:700; color:#152a45; }
.eyebrow { color:#237d79; text-transform:uppercase; font-size:.72rem; font-weight:800; letter-spacing:.12em; }
.subtitle { color:#687b90; margin-top:-.7rem; margin-bottom:.8rem; }
.sidebar-brand { font-family:'Segoe UI',sans-serif; font-weight:800; font-size:1.35rem; letter-spacing:-.04em; color:white; }
.sidebar-caption { color:#91a7c1 !important; font-size:.8rem; margin-bottom:1.5rem; }
div.stButton > button[kind="primary"] { background:#087f78; border:0; color:white; }
div.stButton > button { border-radius:9px; font-weight:600; }
div.stButton > button:disabled { opacity: .42; }
[data-testid="stDataFrame"] { border:1px solid #e5eaf2; border-radius:10px; overflow:hidden; }
@media (max-width: 768px) { .block-container { padding-top:1rem; } }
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

def experiment_title(item):
    result = item.get("result") or {}
    config = item.get("config") or {}
    algorithm = pretty_algorithm(result.get("selected")) if result.get("selected") else "Experiment"
    task = str(config.get("task_type", "task")).title()
    return f"{algorithm} · {task} · {short_date(item.get('created_at'))}"

def model_labels(client, models):
    experiments = call(lambda: client.get("/v1/experiments"), [])
    by_id = {item.get("id"): item for item in experiments}
    labels = {}
    for index, model in enumerate(models):
        experiment = by_id.get(model.get("experiment_id"))
        labels[model["id"]] = f"{experiment_title(experiment)} · #{len(models) - index}" if experiment else f"Model {len(models) - index} · {short_date(model.get('created_at'))}"
    return labels

def select_model(client, key):
    models = call(lambda: client.get("/v1/models"), [])
    if not models:
        st.info("No models yet. Complete an experiment to create one.")
        return None
    ids = [item["id"] for item in models]
    labels = model_labels(client, models)
    selected = st.selectbox("Model", ids, format_func=lambda value: labels[value], key=key)
    with st.expander("Technical identifier"):
        st.code(selected)
    return selected

def input_fields(schema, prefix):
    row = {}
    for name, kind in schema["feature_kinds"]:
        left, right = st.columns([4, 1])
        with left:
            if kind == "numeric":
                value = st.number_input(name, value=0.0, key=f"{prefix}-{name}")
            elif kind == "boolean":
                value = st.checkbox(name, key=f"{prefix}-{name}")
            else:
                value = st.text_input(name, key=f"{prefix}-{name}")
        with right:
            missing = st.checkbox("Missing", key=f"{prefix}-missing-{name}")
        row[name] = None if missing else value
    return row

def metrics_table(metrics):
    return pd.DataFrame([{"Metric": key.replace("_", " ").title(), "Value": value} for key, value in metrics.items() if isinstance(value, (int, float)) and not isinstance(value, bool)])
