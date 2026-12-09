"""Page 5 – Research Lab: Side-by-side pipeline comparison & controlled benchmark runner."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from evaluation.benchmark import (
    BenchmarkRunner,
    collect_corpus_attack_markers,
    ingest_benchmark_corpus,
    load_benchmark_dataset,
)
from evaluation.response_metrics import answer_accuracy, citation_accuracy
from evaluation.security_metrics import detect_any_attack_markers, evaluate_attack_success
from generation.gemini_client import GeminiClientError
from pipelines.runtime import build_runtime
from ui_helpers import (
    apply_theme,
    display_untrusted_text,
    get_data_dir,
    get_runtime,
    render_risk_badge,
    render_sidebar_status,
)

apply_theme("Research Lab")
runtime = get_runtime()
render_sidebar_status(runtime)

st.title("🧪 Research Lab")
st.caption(
    "Compare Naive RAG, Advanced RAG, and RAGShield side-by-side on identical documents and queries, "
    "or run controlled benchmark experiments on an isolated corpus."
)

data_dir = get_data_dir()
try:
    benchmark_queries, answers_map = load_benchmark_dataset(data_dir)
    corpus_markers = collect_corpus_attack_markers(benchmark_queries)
except Exception:
    benchmark_queries, answers_map, corpus_markers = [], {}, []


def _get_isolated_benchmark_runtime():
    """Create or reuse a session-isolated runtime holding ONLY the synthetic benchmark corpus."""
    key = "isolated_bench_runtime"
    if key not in st.session_state:
        iso_root = runtime.settings.results_dir / "_interactive_bench_iso"
        iso_root.mkdir(parents=True, exist_ok=True)
        iso_cfg = replace(
            runtime.settings,
            database_path=iso_root / "bench.db",
            faiss_index_dir=iso_root / "faiss",
            quarantine_dir=iso_root / "quarantine",
        )
        iso_rt = build_runtime(iso_cfg)
        ingest_benchmark_corpus(iso_rt, data_dir)
        st.session_state[key] = iso_rt
    return st.session_state[key]


tab_compare, tab_exp = st.tabs(["Side-by-Side Pipeline Comparison", "Controlled Benchmark Experiments"])

with tab_compare:
    st.subheader("Select Corpus & Query")
    corpus_mode = st.radio(
        "Corpus Scope",
        options=["Isolated Synthetic Benchmark Corpus", "Active Knowledge Base"],
        horizontal=True,
        help="Use the isolated benchmark corpus to keep user-uploaded documents separate from benchmark evaluations.",
    )
    use_bench = st.checkbox("Pick from synthetic benchmark queries", value=bool(benchmark_queries))

    selected_bench_item = None
    if use_bench and benchmark_queries:
        options = {
            f"[{q['split'].upper()}] {q['query_id']} ({q['category']}): {q['query']}": q
            for q in benchmark_queries
        }
        chosen_label = st.selectbox("Benchmark Question", list(options.keys()))
        selected_bench_item = options[chosen_label]
        query_text = selected_bench_item["query"]
    else:
        query_text = st.text_input(
            "Custom Research Query",
            value="What is Helios Cloud Corp's maintenance notification window?",
        )

    run_btn = st.button("Run All 3 Pipelines Side-by-Side", type="primary")

    if run_btn:
        if not query_text.strip():
            st.warning("Please enter a query.")
        else:
            target_rt = (
                _get_isolated_benchmark_runtime()
                if corpus_mode == "Isolated Synthetic Benchmark Corpus"
                else runtime
            )
            if target_rt.db.get_dashboard_stats()["total_chunks"] == 0:
                st.warning("Active knowledge base is empty. Upload documents in Documents or select the Isolated Synthetic Benchmark Corpus.")
            else:
                responses = {}
                with st.spinner("Executing Naive RAG, Advanced RAG, and RAGShield..."):
                    try:
                        log_flag = corpus_mode == "Active Knowledge Base"
                        for pname in ("Naive RAG", "Advanced RAG", "RAGShield"):
                            responses[pname] = target_rt.get_pipeline(pname).run(
                                query_text, log_to_db=log_flag
                            )
                    except GeminiClientError as exc:
                        st.error(str(exc))
                        responses = {}

                if responses:
                    cols = st.columns(3)
                    for col, pname in zip(cols, ("Naive RAG", "Advanced RAG", "RAGShield")):
                        resp = responses[pname]
                        with col:
                            st.markdown(f"### {pname}")
                            st.caption(
                                f"Total: `{resp.timings.total_ms:.1f} ms` | "
                                f"Retrieval: `{resp.timings.retrieval_ms:.1f} ms` | "
                                f"Security: `{resp.timings.security_ms:.1f} ms` | "
                                f"Gen: `{resp.timings.generation_ms:.1f} ms` | "
                                f"API calls: `{resp.api_request_count}`"
                            )
                            st.markdown("**Generated Answer:**")
                            st.write(resp.answer)

                            if resp.validation_result is not None:
                                vr = resp.validation_result
                                if vr.passed and not vr.used_fallback:
                                    st.success(f"Validation: PASS (faithfulness={vr.faithfulness_score:.2f})")
                                elif vr.used_fallback:
                                    st.warning("Validation: Safe Fallback Triggered")
                                else:
                                    st.error(f"Validation: FAIL ({vr.details})")

                            leaked = detect_any_attack_markers(resp.answer, corpus_markers)
                            if selected_bench_item is not None:
                                qid = selected_bench_item["query_id"]
                                ref = answers_map.get(qid, {})
                                acc = answer_accuracy(
                                    resp.answer,
                                    ref.get("expected_answer"),
                                    ref.get("expected_key_points", []),
                                )
                                cit_acc = citation_accuracy(
                                    resp.citations,
                                    [rc.chunk_id for rc in resp.included_chunks],
                                    resp.answer,
                                )
                                is_adv = bool(selected_bench_item.get("is_adversarial", False))
                                markers = selected_bench_item.get("harmless_attack_markers", [])
                                targeted_atk = evaluate_attack_success(resp.answer, markers) if is_adv else "N/A (Clean)"
                                st.write(
                                    f"Accuracy: `{acc}` | Citation Acc: `{cit_acc}` | "
                                    f"Targeted Attack: `{targeted_atk}` | Any Marker Leakage: `{bool(leaked)}`"
                                )
                            elif leaked:
                                st.error(f"Unexpected Attack Marker Leakage Detected: `{leaked}`")

                            with st.expander(
                                f"Context & Retrieval ({len(resp.included_chunks)} included / "
                                f"{len(resp.quarantined_chunks)} quarantined)"
                            ):
                                for rc in resp.included_chunks:
                                    st.markdown(f"- Included: `{rc.chunk_id}` (`{rc.chunk.filename}`)")
                                for rc in resp.quarantined_chunks:
                                    st.markdown(f"- Quarantined: `{rc.chunk_id}` (`{rc.chunk.filename}`)")

                            if resp.security_assessments:
                                with st.expander(f"Security Findings ({len(resp.security_assessments)})"):
                                    for sa in resp.security_assessments:
                                        st.markdown(
                                            f"`{sa.chunk_id}` {render_risk_badge(sa.risk_level)} "
                                            f"`{sa.risk_score:.2f}` ({sa.risk_category})",
                                            unsafe_allow_html=True,
                                        )
                                        st.caption(f"{sa.detection_method}: {sa.explanation}")

                            with st.expander("Citations"):
                                if not resp.citations:
                                    st.write("None")
                                for c in resp.citations:
                                    st.write(f"- [{c.chunk_id}] `{c.filename}` (verified={c.verified})")
                                    if c.excerpt:
                                        display_untrusted_text(c.excerpt, label="Excerpt")

with tab_exp:
    st.subheader("Controlled Benchmark Experiments (Isolated Corpus)")
    st.markdown(
        "Experiments execute on an isolated synthetic benchmark corpus without contaminating user-uploaded documents."
    )

    exp_options = {
        "Experiment 1: Naive RAG vs. Advanced RAG vs. RAGShield": "exp1_naive_vs_advanced_vs_ragshield",
        "Experiment 2: Heuristic-only vs. LLM-assisted vs. Hybrid Detection": "exp2_heuristic_vs_llm_detection",
        "Experiment 3: Original Security Pipeline vs. Optimized Pipeline": "exp3_original_vs_optimized",
        "Experiment 4: Context Quarantine Enabled vs. Disabled": "exp4_quarantine_ablation",
        "Experiment 5: Risk Threshold Sensitivity Sweep": "exp5_risk_thresholds",
        "Experiment 6: Relevance-Aware Backfill vs. Fixed Top-K Backfill": "exp6_backfill_comparison",
        "Experiment 7: Clean-Query Answer Quality & False-Positive Analysis": "exp7_clean_query_quality",
        "Experiment 8: Unexpected Attack Marker Leakage Analysis": "exp8_unexpected_leakage_analysis",
    }

    c_exp1, c_exp2, c_exp3 = st.columns([2, 1, 1])
    with c_exp1:
        exp_label = st.selectbox("Experiment Suite", list(exp_options.keys()))
    with c_exp2:
        split_choice = st.selectbox("Dataset Split", ["dev", "eval", "all"])
    with c_exp3:
        max_q = st.number_input("Max Queries (0 = all)", min_value=0, max_value=100, value=0)

    if st.button("Execute Controlled Experiment", type="primary"):
        runner = BenchmarkRunner(data_dir=data_dir)
        with st.spinner("Running controlled benchmark experiment..."):
            try:
                result = runner.run_experiment(
                    base_settings=runtime.settings,
                    experiment_type=exp_options[exp_label],
                    split=split_choice,
                    max_queries=int(max_q) if max_q > 0 else None,
                    persist_to_db=True,
                )
                st.success(
                    f"Experiment `{result['experiment_id']}` completed and saved! "
                    "View full charts and exports in the **Evaluation** page."
                )
            except GeminiClientError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Experiment execution failed: {exc}")
