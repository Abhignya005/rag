"""RAGShield Streamlit entrypoint with clean sidebar navigation ('Overview' first)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="RAGShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("pages/0_Overview.py", title="Overview", icon="🛡️", default=True),
    st.Page("pages/1_Documents.py", title="Documents", icon="📄"),
    st.Page("pages/2_Secure_Chat.py", title="Secure Chat", icon="💬"),
    st.Page("pages/3_Security_Monitor.py", title="Security Monitor", icon="🔍"),
    st.Page("pages/4_Research_Lab.py", title="Research Lab", icon="🧪"),
    st.Page("pages/5_Evaluation.py", title="Evaluation", icon="📊"),
    st.Page("pages/6_Settings.py", title="Settings", icon="⚙️"),
]

navigation = st.navigation(pages)
navigation.run()
