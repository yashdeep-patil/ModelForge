"""ModelForge dashboard: all application operations go through FastAPI."""
import os
import streamlit as st
from ui.client import Client
from ui.shared import STYLE
from ui.pages import overview, datasets, experiments, evaluation, explainability, registry, predictions, monitoring


def navigate(page):
    st.session_state["workspace_page"] = page
    st.query_params["page"] = page


def main():
    st.set_page_config(page_title="ModelForge", page_icon="◈", layout="wide", initial_sidebar_state="auto")
    st.markdown(STYLE, unsafe_allow_html=True)
    client = Client()
    pages = {"Overview": overview.render, "Dataset Intelligence": datasets.render, "Experiment Studio": experiments.render, "Evaluation": evaluation.render, "Explainability": explainability.render, "Model Registry": registry.render, "Predictions": predictions.render, "Monitoring": monitoring.render}
    workflow = list(pages)
    icons = {"Overview": "◫", "Dataset Intelligence": "▦", "Experiment Studio": "⚗", "Evaluation": "◴", "Explainability": "✧", "Model Registry": "▤", "Predictions": "➤", "Monitoring": "◉"}
    requested = st.query_params.get("page", "Overview")
    if st.session_state.get("workspace_page") != requested:
        st.session_state["workspace_page"] = requested if requested in pages else "Overview"
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">◈ ModelForge</div><div class="sidebar-caption">ML engineering workspace</div>', unsafe_allow_html=True)
        selected = st.radio(
            "Workspace", workflow, key="workspace_page", label_visibility="collapsed",
            format_func=lambda page: f"{icons[page]}   {page}",
            on_change=lambda: navigate(st.session_state["workspace_page"]),
        )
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
    position = workflow.index(selected)
    previous = workflow[position - 1] if position else None
    following = workflow[position + 1] if position + 1 < len(workflow) else None
    st.divider()
    left, right = st.columns(2)
    left.button(f"← Previous · {previous}" if previous else "← Previous", key="previous-page",
                disabled=previous is None, on_click=navigate, args=(previous,), width="stretch")
    right.button(f"Next · {following} →" if following else "Next →", key="next-page",
                 disabled=following is None, on_click=navigate, args=(following,), width="stretch")
