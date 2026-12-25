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
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .28rem .3rem; }
.block-container { padding-top: 3.5rem; max-width: 1380px; }
[data-testid="stHeader"] { background: #f6f8fb; }
h1,h2,h3 { font-family: 'Segoe UI', sans-serif; letter-spacing: -.035em; color:#10213a; }
h1 { font-size: 2rem !important; }
[data-testid="stMetric"] { background:white; border:1px solid #e5eaf2; border-radius:14px; padding: 1rem 1.15rem; box-shadow: 0 3px 14px rgba(21,39,65,.035); }
[data-testid="stMetricLabel"] { color:#63758b; font-weight:600; }
[data-testid="stMetricValue"] { font-family:'Segoe UI',sans-serif; font-weight:700; color:#152a45; }
.eyebrow { color:#237d79; text-transform:uppercase; font-size:.72rem; font-weight:800; letter-spacing:.12em; }
.subtitle { color:#687b90; margin-top:-.6rem; margin-bottom:1.4rem; }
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

def select_model(client, key):
    models = call(lambda: client.get("/v1/models"), [])
    if not models:
        st.info("No models yet. Complete an experiment to create one.")
        return None
    ids = [item["id"] for item in models]
    return st.selectbox("Model", ids, format_func=lambda value: value[:20], key=key)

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
