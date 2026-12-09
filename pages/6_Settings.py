"""Page 7 – Settings: Runtime configuration with validation."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from ui_helpers import (
    apply_theme,
    get_runtime,
    get_settings,
    render_sidebar_status,
    update_settings_and_rebuild,
)

apply_theme("Settings")
runtime = get_runtime()
render_sidebar_status(runtime)
settings = get_settings()

st.title("⚙️ Settings")
st.caption("Configure retrieval, chunking, generation, and security policy parameters. All values are validated before applying.")

with st.form("ragshield_settings_form"):
    st.subheader("LLM & Generation")
    col1, col2, col3 = st.columns(3)
    with col1:
        model_options = [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-2.5-pro",
            "gemini-3.1-flash-lite",
        ]
        if settings.gemini_model and settings.gemini_model not in model_options:
            model_options.insert(0, settings.gemini_model)
        gemini_model = st.selectbox(
            "Gemini Model",
            options=model_options,
            index=model_options.index(settings.gemini_model),
        )
    with col2:
        gemini_temperature = st.slider(
            "Generation Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.gemini_temperature),
            step=0.05,
        )
    with col3:
        use_mock_llm = st.checkbox(
            "Use Mock LLM Simulator (offline deterministic testing)",
            value=bool(settings.use_mock_llm),
        )

    st.subheader("Chunking & Retrieval")
    c4, c5, c6 = st.columns(3)
    with c4:
        chunk_size = st.number_input("Chunk Size (chars)", min_value=100, max_value=4000, value=int(settings.chunk_size), step=50)
        chunk_overlap = st.number_input("Chunk Overlap (chars)", min_value=0, max_value=2000, value=int(settings.chunk_overlap), step=25)
    with c5:
        dense_top_k = st.number_input("Dense Top-K", min_value=1, max_value=50, value=int(settings.dense_top_k))
        sparse_top_k = st.number_input("Sparse Top-K", min_value=1, max_value=50, value=int(settings.sparse_top_k))
    with c6:
        rerank_top_k = st.number_input("Reranking Candidates", min_value=1, max_value=50, value=int(settings.rerank_top_k))
        final_context_k = st.number_input("Final Context Chunks", min_value=1, max_value=20, value=int(settings.final_context_k))

    enable_reranking = st.checkbox("Enable Cross-Encoder Reranking", value=bool(settings.enable_reranking))

    st.subheader("Security, Optimization & Validation")
    s1, s2, s3 = st.columns(3)
    det_modes = ["selective_hybrid", "hybrid", "rule_only", "llm_only"]
    with s1:
        detection_mode = st.selectbox(
            "Detection Mode",
            options=det_modes,
            index=det_modes.index(settings.security_detection_mode)
            if settings.security_detection_mode in det_modes
            else 0,
        )
        medium_policy = st.selectbox(
            "Medium-Risk Policy",
            options=["exclude", "validate"],
            index=["exclude", "validate"].index(settings.medium_risk_policy),
        )
        enable_quarantine = st.checkbox(
            "Enable Context Quarantine",
            value=bool(settings.enable_context_quarantine),
        )
    with s2:
        risk_med = st.slider(
            "Medium Risk Threshold",
            min_value=0.05,
            max_value=0.90,
            value=float(settings.risk_medium_threshold),
            step=0.05,
        )
        risk_high = st.slider(
            "High Risk Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(settings.risk_high_threshold),
            step=0.05,
        )
        enable_cache = st.checkbox(
            "Enable Security Assessment Cache",
            value=bool(settings.enable_security_cache),
        )
        enable_batch = st.checkbox(
            "Enable Batch LLM Inspection",
            value=bool(settings.enable_batch_security),
        )
    with s3:
        enable_val = st.checkbox("Enable Response Validation", value=bool(settings.enable_response_validation))
        enable_llm_faith = st.checkbox(
            "Enable Optional LLM Faithfulness Check",
            value=bool(settings.enable_llm_faithfulness_check),
        )
        enable_rel_backfill = st.checkbox(
            "Enable Relevance-Aware Context Backfill",
            value=bool(settings.enable_relevance_aware_backfill),
        )
        min_rerank = st.number_input(
            "Min Rerank Score (Backfill Floor)",
            min_value=-20.0,
            max_value=20.0,
            value=float(settings.min_rerank_score),
            step=0.5,
        )

    submitted = st.form_submit_button("Validate & Apply Settings", type="primary")
    if submitted:
        try:
            updated = replace(
                settings,
                gemini_model=gemini_model,
                gemini_temperature=float(gemini_temperature),
                use_mock_llm=bool(use_mock_llm),
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
                dense_top_k=int(dense_top_k),
                sparse_top_k=int(sparse_top_k),
                rerank_top_k=int(rerank_top_k),
                final_context_k=int(final_context_k),
                enable_reranking=bool(enable_reranking),
                security_detection_mode=detection_mode,  # type: ignore[arg-type]
                medium_risk_policy=medium_policy,  # type: ignore[arg-type]
                risk_medium_threshold=float(risk_med),
                risk_high_threshold=float(risk_high),
                enable_response_validation=bool(enable_val),
                enable_llm_faithfulness_check=bool(enable_llm_faith),
                enable_context_quarantine=bool(enable_quarantine),
                enable_security_cache=bool(enable_cache),
                enable_batch_security=bool(enable_batch),
                enable_relevance_aware_backfill=bool(enable_rel_backfill),
                min_rerank_score=float(min_rerank),
            )
            update_settings_and_rebuild(updated)
            st.success("Settings validated and applied to the active runtime!")
        except ValueError as exc:
            st.error(f"Invalid configuration: {exc}")
        except Exception as exc:
            st.error(f"Failed to apply settings: {exc}")

