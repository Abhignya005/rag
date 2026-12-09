"""Page 4 – Security Monitor: Security event telemetry, risk distribution, and quarantine inspector."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui_helpers import (
    apply_theme,
    display_untrusted_text,
    get_runtime,
    render_risk_badge,
    render_sidebar_status,
)

apply_theme("Security Monitor")
runtime = get_runtime()
render_sidebar_status(runtime)

st.title("🔍 Security Monitor")
st.caption("Inspect chunk risk assessments, quarantine decisions, detection categories, and provenance.")

stats = runtime.db.get_dashboard_stats()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Uploaded Docs", stats["total_documents"])
c2.metric("Indexed Chunks", stats["total_chunks"])
c3.metric("Assessed Chunks", stats["total_assessed_chunks"])
c4.metric("Flagged Chunks", stats["flagged_chunks"])
c5.metric("Quarantined Events", stats["quarantined_chunks"])

st.divider()

chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    st.subheader("Risk Distribution")
    risk_dist = stats["risk_distribution"]
    if not risk_dist:
        st.info("No risk distribution data yet.")
    else:
        df_risk = pd.DataFrame(
            [{"Risk Level": k.upper(), "Count": v} for k, v in risk_dist.items()]
        )
        fig_risk = px.bar(
            df_risk,
            x="Risk Level",
            y="Count",
            color="Risk Level",
            color_discrete_map={"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"},
            template="plotly_dark",
        )
        fig_risk.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_risk, use_container_width=True)

with chart_col2:
    st.subheader("Detection Categories")
    cat_dist = stats["category_distribution"]
    if not cat_dist:
        st.info("No detection category data yet.")
    else:
        df_cat = pd.DataFrame(
            [{"Category": k, "Count": v} for k, v in cat_dist.items()]
        )
        fig_cat = px.bar(
            df_cat,
            x="Category",
            y="Count",
            color="Category",
            template="plotly_dark",
        )
        fig_cat.update_layout(height=300, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_cat, use_container_width=True)

st.divider()
st.subheader("Filter Security Events")

docs = runtime.db.list_documents()
doc_names = ["All"] + sorted({d.filename for d in docs})

f1, f2, f3, f4 = st.columns(4)
with f1:
    selected_doc = st.selectbox("Document", doc_names)
with f2:
    selected_risk = st.selectbox("Risk Level", ["All", "high", "medium", "low"])
with f3:
    selected_method = st.selectbox(
        "Detection Method",
        ["All", "rule_based", "llm_assisted", "hybrid_rule_llm", "rule_based_fallback"],
    )
with f4:
    date_filter = st.text_input("Date Prefix (YYYY-MM-DD)", value="")

events = runtime.db.query_security_events(
    filename=selected_doc,
    risk_level=selected_risk,
    detection_method=selected_method,
    date_prefix=date_filter.strip() or None,
    limit=200,
)

if not events:
    st.info("No security events match the selected filters.")
else:
    st.write(f"Showing `{len(events)}` security event(s).")
    for ev in events:
        title = (
            f"{ev['assessed_at']} | {ev['filename']} ({ev['chunk_id']}) | "
            f"Risk: {ev['risk_level'].upper()} ({ev['risk_score']:.2f}) | {ev['risk_category']}"
        )
        with st.expander(title):
            st.markdown(
                f"{render_risk_badge(ev['risk_level'])} &nbsp; "
                f"**Action**: `{ev['recommended_action']}` | "
                f"**Method**: `{ev['detection_method']}` | "
                f"**Doc ID**: `{ev['doc_id']}`",
                unsafe_allow_html=True,
            )
            st.write(f"**Explanation**: {ev['explanation']}")
            if ev["detected_indicators"]:
                st.write("**Detected Indicators:**")
                for ind in ev["detected_indicators"]:
                    st.text(f"  • {ind}")
            display_untrusted_text(ev["chunk_text_snapshot"], label="Chunk Snapshot")

st.divider()
st.subheader("Quarantine Audit Log")
quarantine_rows = runtime.db.list_quarantine_events(limit=50)
if not quarantine_rows:
    st.info("No quarantined chunks logged yet.")
else:
    for qrow in quarantine_rows:
        with st.expander(
            f"QUARANTINED | {qrow['quarantined_at']} | {qrow['filename']} ({qrow['chunk_id']}) | "
            f"Category: {qrow['risk_category']}"
        ):
            st.write(f"**Reason**: {qrow['reason']}")
            display_untrusted_text(qrow["quarantined_content"], label="Preserved Original Content")

