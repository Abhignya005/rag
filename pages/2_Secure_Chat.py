"""Page 3 – Secure Chat: Interactive query execution across Naive, Advanced, and RAGShield."""

from __future__ import annotations

import streamlit as st

from generation.gemini_client import GeminiClientError
from ui_helpers import (
    apply_theme,
    display_untrusted_text,
    get_runtime,
    render_risk_badge,
    render_sidebar_status,
)

apply_theme("Secure Chat")
runtime = get_runtime()
render_sidebar_status(runtime)

st.title("💬 Secure Chat")
st.caption("Select a RAG pipeline, submit a question, and inspect citations, evidence, security checks, and validation.")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

col_pipe, col_clear = st.columns([3, 1])
with col_pipe:
    selected_pipeline = st.radio(
        "Select RAG Pipeline",
        options=["RAGShield", "Advanced RAG", "Naive RAG"],
        horizontal=True,
    )
with col_clear:
    if st.button("Clear Chat History"):
        st.session_state["chat_history"] = []
        st.rerun()

query = st.chat_input("Ask a question about your indexed documents...")

if query:
    pipeline = runtime.get_pipeline(selected_pipeline)
    with st.spinner(f"Running {selected_pipeline}..."):
        try:
            response = pipeline.run(query, log_to_db=True)
            st.session_state["chat_history"].append(response)
        except GeminiClientError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Pipeline execution error: {exc}")

for idx, resp in enumerate(reversed(st.session_state["chat_history"])):
    with st.container():
        st.markdown(f"#### Q: {resp.query}")
        badge_mode = "Mock Test Response" if resp.is_mock else f"Gemini ({resp.model_name})"
        st.caption(
            f"Pipeline: **{resp.pipeline_name}** | Provider: `{badge_mode}` | "
            f"Total Latency: `{resp.timings.total_ms:.1f} ms`"
        )

        if resp.error and not resp.retrieved_chunks:
            st.warning(resp.answer)
        else:
            st.markdown(resp.answer)

        # Validation badge
        if resp.validation_result is not None:
            vr = resp.validation_result
            if vr.passed and not vr.used_fallback:
                st.success(
                    f"Validation Passed | Faithfulness Score: `{vr.faithfulness_score:.2f}` | "
                    f"Valid Citations: `{len(vr.valid_cited_chunk_ids)}`"
                )
            elif vr.used_fallback:
                st.warning(f"Safe Fallback Returned | {vr.details}")
            else:
                st.error(f"Validation Issues: {vr.details}")

        tab_cit, tab_ret, tab_sec, tab_lat = st.tabs(
            ["Citations", "Retrieved & Included Evidence", "Security Assessments", "Timings"]
        )

        with tab_cit:
            if not resp.citations:
                st.info("No citations extracted from this response.")
            else:
                for cit in resp.citations:
                    status = "Verified" if cit.verified else "Unverified"
                    st.markdown(
                        f"- **[{cit.chunk_id}]** — `{cit.filename}` (Page: `{cit.page_number or 'N/A'}`) • **{status}**"
                    )
                    if cit.excerpt:
                        display_untrusted_text(cit.excerpt, label="Cited Excerpt")

        with tab_ret:
            st.write(
                f"Retrieved candidates: `{len(resp.retrieved_chunks)}` | "
                f"Included in generation context: `{len(resp.included_chunks)}` | "
                f"Quarantined/Excluded: `{len(resp.quarantined_chunks)}`"
            )
            for rc in resp.retrieved_chunks:
                in_ctx = any(inc.chunk_id == rc.chunk_id for inc in resp.included_chunks)
                tag = "INCLUDED" if in_ctx else "EXCLUDED/QUARANTINED"
                with st.expander(
                    f"Rank #{rc.final_rank} | {rc.chunk_id} ({rc.chunk.filename}) | {tag}"
                ):
                    st.write(
                        f"Dense: `{rc.dense_score}` | Sparse: `{rc.sparse_score}` | "
                        f"RRF: `{rc.rrf_score}` | Rerank: `{rc.rerank_score}`"
                    )
                    display_untrusted_text(rc.chunk.chunk_text, label="Chunk Text")

        with tab_sec:
            if not resp.security_assessments:
                st.info("Security assessment is not applied in Naive/Advanced pipelines.")
            else:
                for sa in resp.security_assessments:
                    st.markdown(
                        f"**{sa.chunk_id}** (`{sa.filename}`) — {render_risk_badge(sa.risk_level)} "
                        f"Score: `{sa.risk_score:.2f}` | Category: `{sa.risk_category}` | "
                        f"Action: `{sa.recommended_action}`",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Method: `{sa.detection_method}` — {sa.explanation}")
                    if sa.detected_indicators:
                        for ind in sa.detected_indicators:
                            st.text(f"  • {ind}")

        with tab_lat:
            st.json(resp.timings.to_dict())

        st.divider()

