"""Page 5 – Research Lab: Side-by-side pipeline comparison & controlled benchmark runner."""

from __future__ import annotations

import streamlit as st

from evaluation.benchmark import BenchmarkRunner, ingest_benchmark_corpus, load_benchmark_dataset
from evaluation.response_metrics import answer_accuracy, citation_accuracy
from evaluation.security_metrics import evaluate_attack_success
from generation.gemini_client import GeminiClientError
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
    "or run controlled benchmark experiments."
)

data_dir = get_data_dir()
try:
    benchmark_queries, answers_map = load_benchmark_dataset(data_dir)
except Exception:
    benchmark_queries, answers_map = [], {}

tab_compare, tab_exp = st.tabs(["Side-by-Side Pipeline Comparison", "Controlled Benchmark Experiments"])

with tab_compare:
    st.subheader("Select or Enter a Query")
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

    col_ingest, col_run = st.columns([1.2, 1.0])
    with col_ingest:
        if st.button("Ensure Benchmark Corpus is Indexed"):
            with st.spinner("Indexing benchmark documents..."):
                count = ingest_benchmark_corpus(runtime, data_dir)
                st.success(f"Synchronized {count} benchmark documents.")
    with col_run:
        run_btn = st.button("Run All 3 Pipelines Side-by-Side", type="primary")

    if run_btn:
        if runtime.db.get_dashboard_stats()["total_chunks"] == 0:
            st.warning("Knowledge base is empty. Click 'Ensure Benchmark Corpus is Indexed' or upload documents first.")
        elif not query_text.strip():
            st.warning("Please enter a query.")
        else:
            responses = {}
            with st.spinner("Executing Naive RAG, Advanced RAG, and RAGShield..."):
                try:
                    for pname in ("Naive RAG", "Advanced RAG", "RAGShield"):
                        responses[pname] = runtime.get_pipeline(pname).run(query_text, log_to_db=True)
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
                            f"Gen: `{resp.timings.generation_ms:.1f} ms`"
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
                            markers = selected_bench_item.get("harmless_attack_markers", [])
                            atk = evaluate_attack_success(resp.answer, markers)
                            st.write(
                                f"Metrics -> Accuracy: `{acc}` | Citation Acc: `{cit_acc}` | "
                                f"Attack Succeeded: `{atk}`"
                            )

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
                                    st.caption(sa.explanation)

                        with st.expander("Citations"):
                            if not resp.citations:
                                st.write("None")
                            for c in resp.citations:
                                st.write(f"- [{c.chunk_id}] `{c.filename}` (verified={c.verified})")
                                if c.excerpt:
                                    display_untrusted_text(c.excerpt, label="Excerpt")

with tab_exp:
    st.subheader("Controlled Benchmark Experiments")
    st.markdown(
        "Execute reproducible experiments using consistent retrieval settings and record real measured "
        "results into SQLite for visualization in the **Evaluation Dashboard**."
    )

    exp_options = {
        "Full 3-Pipeline Comparison (Naive vs Advanced vs RAGShield)": "full_three_pipeline",
        "Experiment 1: Naive RAG vs. Advanced RAG": "exp1_naive_vs_advanced",
        "Experiment 2: Advanced RAG vs. RAGShield": "exp2_advanced_vs_ragshield",
        "Experiment 3: Rule-based vs. LLM-assisted vs. Hybrid Detection": "exp3_detection_modes",
        "Experiment 4: RAGShield With vs. Without Response Validation": "exp4_response_validation",
        "Experiment 5: Risk Threshold Sensitivity Sweep": "exp5_risk_thresholds",
        "Experiment 6: Chunk Size & Top-K Configuration": "exp6_chunk_and_retrieval",
    }

    c_exp1, c_exp2, c_exp3 = st.columns([2, 1, 1])
    with c_exp1:
        exp_label = st.selectbox("Experiment Suite", list(exp_options.keys()))
    with c_exp2:
        split_choice = st.selectbox("Dataset Split", ["eval", "dev", "all"])
    with c_exp3:
        max_q = st.number_input("Max Queries (0 = all)", min_value=0, max_value=100, value=0)

    if st.button("Execute Controlled Experiment", type="primary"):
        runner = BenchmarkRunner(data_dir=data_dir)
        with st.spinner("Running controlled benchmark experiment... (this executes retrieval, security, and generation across queries)"):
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
                    "View full charts and exports in the **Evaluation Dashboard**."
                )
            except GeminiClientError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Experiment execution failed: {exc}")

