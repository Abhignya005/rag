"""Shared Streamlit styling, session runtime management, and safe display helpers."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from config.settings import AppSettings
from pipelines.runtime import RAGShieldRuntime, build_runtime


DARK_CYBER_CSS = """
<style>
:root {
    --bg-primary: #0b1120;
    --bg-card: #111827;
    --bg-card-alt: #172033;
    --border-subtle: #1e293b;
    --accent-blue: #38bdf8;
    --accent-teal: #14b8a6;
    --text-primary: #f1f5f9;
    --text-muted: #94a3b8;
    --status-green: #22c55e;
    --status-amber: #f59e0b;
    --status-red: #ef4444;
}

.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

section[data-testid="stSidebar"] {
    background-color: #080d1a;
    border-right: 1px solid var(--border-subtle);
}

.rag-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
}

.rag-badge-low {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background-color: rgba(34, 197, 94, 0.15);
    color: #4ade80;
    border: 1px solid rgba(34, 197, 94, 0.35);
}

.rag-badge-medium {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background-color: rgba(245, 158, 11, 0.15);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.35);
}

.rag-badge-high {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background-color: rgba(239, 68, 68, 0.15);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.35);
}

.rag-badge-info {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background-color: rgba(56, 189, 248, 0.15);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35);
}
</style>
"""


def apply_theme(page_title: str = "RAGShield") -> None:
    """Configure Streamlit page (if not already configured by router) and apply dark theme."""
    try:
        st.set_page_config(
            page_title=f"{page_title} | RAGShield",
            page_icon="🛡️",
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except Exception:
        pass
    st.markdown(DARK_CYBER_CSS, unsafe_allow_html=True)


def get_settings() -> AppSettings:
    """Return active session AppSettings, initializing from .env on first load."""
    if "app_settings" not in st.session_state:
        st.session_state["app_settings"] = AppSettings.from_env()
    return st.session_state["app_settings"]


def get_runtime(force_rebuild: bool = False) -> RAGShieldRuntime:
    """Return cached RAGShieldRuntime for the current Streamlit session."""
    settings = get_settings()
    if force_rebuild or "runtime" not in st.session_state:
        st.session_state["runtime"] = build_runtime(settings)
    return st.session_state["runtime"]


def update_settings_and_rebuild(new_settings: AppSettings) -> RAGShieldRuntime:
    """Validate and apply updated settings, rebuilding the runtime cleanly."""
    new_settings.validate()
    st.session_state["app_settings"] = new_settings
    st.session_state["runtime"] = build_runtime(new_settings)
    return st.session_state["runtime"]


def render_sidebar_status(runtime: RAGShieldRuntime) -> None:
    """Render concise system status and prototype disclaimer in the sidebar."""
    with st.sidebar:
        st.markdown("### 🛡️ RAGShield")
        st.caption("Secure RAG Research Prototype")

        has_key = runtime.gemini_client.has_api_key()
        if runtime.settings.use_mock_llm:
            st.warning("LLM Mode: **Mock Test Simulator** (offline deterministic mode)")
        elif has_key:
            st.success(f"LLM Mode: **Live Gemini** (`{runtime.settings.gemini_model}`)")
        else:
            st.error("API Key: Missing `GEMINI_API_KEY` in `.env` (enable Mock Mode in Settings to test offline)")

        stats = runtime.db.get_dashboard_stats()
        col1, col2 = st.columns(2)
        col1.metric("Docs", stats["total_documents"])
        col2.metric("Chunks", stats["total_chunks"])
        col1.metric("Flagged", stats["flagged_chunks"])
        col2.metric("Quarantined", stats["quarantined_chunks"])

        st.divider()
        st.caption(
            "Research prototype notice: Prompt injection defenses reduce risk but do not "
            "guarantee complete immunity."
        )


def render_risk_badge(risk_level: str) -> str:
    """Return safe HTML span badge for a validated risk level enum string."""
    level = risk_level.lower()
    if level == "high":
        return '<span class="rag-badge-high">HIGH RISK</span>'
    if level == "medium":
        return '<span class="rag-badge-medium">MEDIUM RISK</span>'
    return '<span class="rag-badge-low">LOW RISK</span>'


def display_untrusted_text(text: str, label: str = "Content Preview") -> None:
    """Safely render untrusted document content as escaped plain text (never executable HTML)."""
    st.caption(f"{label} (rendered as escaped plain text)")
    st.code(html.unescape(text) if False else text, language=None)


def get_data_dir() -> Path:
    return get_settings().project_root / "data"

