"""ModelForge dashboard: all application operations go through FastAPI."""
import os
import streamlit as st
from ui.client import Client
from ui.shared import STYLE
from ui.pages import overview, datasets, experiments, evaluation, explainability, registry, predictions, monitoring

def main():
    st.set_page_config(page_title="ModelForge", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
    st.markdown(STYLE, unsafe_allow_html=True)
    client = Client()
    pages = {"Overview": overview.render, "Dataset Intelligence": datasets.render, "Experiment Studio": experiments.render, "Evaluation": evaluation.render, "Explainability": explainability.render, "Model Registry": registry.render, "Predictions": predictions.render, "Monitoring": monitoring.render}
    icons = {"Overview": "◫", "Dataset Intelligence": "▦", "Experiment Studio": "⚗", "Evaluation": "◴", "Explainability": "✧", "Model Registry": "▤", "Predictions": "➤", "Monitoring": "◉"}
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">◈ ModelForge</div><div class="sidebar-caption">ML engineering workspace</div>', unsafe_allow_html=True)
        requested = st.query_params.get("page", "Overview")
        selected = st.radio("WORKSPACE", list(pages), index=list(pages).index(requested) if requested in pages else 0, label_visibility="collapsed", format_func=lambda page: f"{icons[page]}   {page}")
        st.divider()
        try:
            status = client.get("/ready")
            st.caption("●  API connected" if status.get("status") == "ready" else "○  API unavailable")
        except Exception:
            st.caption("○  API unavailable")
        st.caption("Local workspace · single user")
    if os.environ.get("MODELFORGE_DEMO_MODE") == "synthetic":
        st.info("Synthetic demo workspace · experiment results are illustrative. Historical benchmarks are labelled separately.")
    pages[selected](client)
