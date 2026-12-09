"""Page 1 – Overview: RAGShield Cybersecurity Research Dashboard."""

from __future__ import annotations

import streamlit as st

from ui_helpers import (
    apply_theme,
    get_runtime,
    render_risk_badge,
    render_sidebar_status,
)

apply_theme("Overview")
runtime = get_runtime()
render_sidebar_status(runtime)

st.title("🛡️ RAGShield – Secure Retrieval-Augmented Generation")
st.markdown(
    "Research environment for defending RAG pipelines against **indirect prompt injection attacks** "
    "using hybrid retrieval, heuristic + batched/selective LLM detection, relevance-aware context isolation, "
    "secure prompt separation, and post-generation response validation."
)

stats = runtime.db.get_dashboard_stats()
index_meta = runtime.db.get_index_metadata("primary_faiss")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Uploaded Documents", stats["total_documents"])
m2.metric("Indexed Chunks", stats["total_chunks"])
m3.metric("Assessed Chunks", stats["total_assessed_chunks"])
m4.metric("Flagged Chunks", stats["flagged_chunks"])
m5.metric("Quarantined Events", stats["quarantined_chunks"])

st.divider()

col_arch, col_status = st.columns([1.3, 1.0])

with col_arch:
    st.subheader("System Architecture & Pipelines")
    st.markdown(
        """
        **End-to-End Flow**
        1. **Ingestion**: Untrusted file validation (`PDF/TXT/MD`), SHA-256 deduplication, recursive chunking (`800/150`).
        2. **Hybrid Retrieval**: Dense FAISS (`all-MiniLM-L6-v2`) + Sparse BM25 -> Reciprocal Rank Fusion (`k=60`) -> Cross-Encoder Reranking (`ms-marco-MiniLM-L-6-v2`).
        3. **Optimized Security Layer**: Cached & batched heuristic + selective LLM-assisted injection detection across 7 attack categories.
        4. **Relevance-Aware Context Isolation**: High-risk chunks quarantined; medium-risk chunks verified or excluded; relevance-filtered backfill avoids unrelated docs.
        5. **Secure Generation & Validation**: Explicit instruction/data boundaries, multi-ID `[chunk_id]` citations, and post-generation validation with bounded retry.
        """
    )
    st.info(
        "**Three Selectable Pipelines**: **Naive RAG** (Dense baseline) • "
        "**Advanced RAG** (Hybrid + Rerank, unprotected) • "
        "**RAGShield** (Hybrid + Rerank + Security Isolation + Validation)"
    )

with col_status:
    st.subheader("System Status")
    has_key = runtime.gemini_client.has_api_key()
    st.markdown(
        f"""
        - **Embedding Model**: `{runtime.settings.embedding_model}`
        - **Reranker Model**: `{runtime.settings.reranker_model}` (`enabled={runtime.settings.enable_reranking}`)
        - **Generation Model**: `{"mock-ragshield-simulator (Mock Mode)" if runtime.settings.use_mock_llm else runtime.settings.gemini_model}`
        - **Gemini API Key Configured**: `{"Yes" if has_key else "No (check .env)"}`
        - **Detection Mode**: `{runtime.settings.security_detection_mode}` (`cache={runtime.settings.enable_security_cache}`, `batch={runtime.settings.enable_batch_security}`)
        - **Relevance Backfill**: `{"Enabled" if runtime.settings.enable_relevance_aware_backfill else "Fixed Top-K"}` (`min_rerank={runtime.settings.min_rerank_score}`)
        - **Risk Thresholds**: Medium `>= {runtime.settings.risk_medium_threshold:.2f}`, High `>= {runtime.settings.risk_high_threshold:.2f}`
        - **FAISS Vectors**: `{index_meta["total_vectors"] if index_meta else runtime.vector_store.total_vectors}`
        """
    )

st.divider()
st.subheader("Recent Security Events")
recent_events = runtime.db.query_security_events(limit=8)
if not recent_events:
    st.info("No security assessment events recorded yet. Run a query in **Secure Chat** or **Research Lab**.")
else:
    for ev in recent_events:
        with st.container():
            c1, c2, c3, c4 = st.columns([2, 1.2, 1.5, 2.3])
            c1.write(f"**{ev['filename']}** (`{ev['chunk_id']}`)")
            c2.markdown(render_risk_badge(ev["risk_level"]), unsafe_allow_html=True)
            c3.write(f"Score: `{ev['risk_score']:.2f}` | `{ev['risk_category']}`")
            c4.write(f"Action: `{ev['recommended_action']}` | `{ev['assessed_at']}`")

