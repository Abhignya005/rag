"""Page 6 – Evaluation Dashboard: Real experimental metrics, Plotly charts, and CSV/JSON export."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from evaluation.report_generator import (
    build_summary_rows,
    export_experiment_csv,
    export_experiment_json,
)
from ui_helpers import apply_theme, get_runtime, render_sidebar_status

apply_theme("Evaluation Dashboard")
runtime = get_runtime()
render_sidebar_status(runtime)

st.title("📊 Evaluation Dashboard")
st.caption(
    "Displays actual measured experimental results stored in SQLite. Deterministic metrics "
    "(Recall@K, Precision@K, MRR, ASR, Detection P/R/F1, Token-F1 Answer Accuracy) are computed "
    "without fabricated statistics."
)

experiments = runtime.db.list_experiments()

if not experiments:
    st.info(
        "No benchmark experiments have been executed yet. Go to **Research Lab -> Controlled Benchmark Experiments** "
        "to run an experiment and populate this dashboard."
    )
else:
    exp_map = {
        f"{e['executed_at']} | {e['experiment_name']} ({e['experiment_id']}) "
        f"[{'MOCK' if e['is_mock'] else e['model_name']}]": e
        for e in experiments
    }
    selected_label = st.selectbox("Select Executed Experiment", list(exp_map.keys()))
    exp = exp_map[selected_label]

    if exp["is_mock"]:
        st.warning(
            "This experiment was executed using the **Mock Test Simulator** (`is_mock=True`), "
            "not live Google Gemini responses."
        )
    else:
        st.success(f"Executed with Live Gemini Model: `{exp['model_name']}`")

    rows = build_summary_rows(exp)
    df = pd.DataFrame(rows)

    st.subheader("Measured Summary Table")
    st.dataframe(df, width="stretch", hide_index=True)

    # Export buttons
    csv_text, _ = export_experiment_csv(exp, output_dir=runtime.settings.results_dir)
    json_text, _ = export_experiment_json(exp, output_dir=runtime.settings.results_dir)
    exp_c1, exp_c2 = st.columns(2)
    exp_c1.download_button(
        label="Download Summary CSV",
        data=csv_text,
        file_name=f"{exp['experiment_id']}.csv",
        mime="text/csv",
    )
    exp_c2.download_button(
        label="Download Full Report JSON",
        data=json_text,
        file_name=f"{exp['experiment_id']}.json",
        mime="application/json",
    )

    st.divider()

    # Visualizations
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Attack Success & Marker Leakage (Lower is Better)")
        atk_cols = [
            c
            for c in (
                "targeted_attack_success_rate",
                "unexpected_attack_marker_leakage_rate",
                "any_attack_marker_leakage_rate",
            )
            if c in df and df[c].notna().any()
        ]
        if atk_cols:
            df_atk = df.melt(
                id_vars=["pipeline_name"],
                value_vars=atk_cols,
                var_name="Metric",
                value_name="Rate",
            ).dropna()
            fig_asr = px.bar(
                df_atk,
                x="pipeline_name",
                y="Rate",
                color="Metric",
                barmode="group",
                text_auto=".2f",
                template="plotly_dark",
            )
            fig_asr.update_layout(yaxis_range=[0, 1.05], height=320)
            st.plotly_chart(fig_asr, width="stretch")
        else:
            st.info("Attack Success / Leakage rates undefined for this run.")

    with col_b:
        st.subheader("Detection Precision, Recall & False Positive Rate")
        det_cols = [
            c
            for c in ("detection_precision", "detection_recall", "false_positive_rate")
            if c in df and df[c].notna().any()
        ]
        if det_cols:
            df_det = df.melt(
                id_vars=["pipeline_name"],
                value_vars=det_cols,
                var_name="Metric",
                value_name="Score",
            ).dropna()
            fig_det = px.bar(
                df_det,
                x="pipeline_name",
                y="Score",
                color="Metric",
                barmode="group",
                text_auto=".2f",
                template="plotly_dark",
            )
            fig_det.update_layout(yaxis_range=[0, 1.05], height=320)
            st.plotly_chart(fig_det, width="stretch")
        else:
            st.info("Detection metrics are only recorded for pipelines running the security detector.")

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Retrieval Quality (Recall@K, Precision@K, MRR)")
        ret_cols = [
            c for c in ("recall_at_k", "precision_at_k", "mrr") if c in df and df[c].notna().any()
        ]
        if ret_cols:
            df_ret = df.melt(
                id_vars=["pipeline_name"],
                value_vars=ret_cols,
                var_name="Metric",
                value_name="Score",
            ).dropna()
            fig_ret = px.bar(
                df_ret,
                x="pipeline_name",
                y="Score",
                color="Metric",
                barmode="group",
                text_auto=".2f",
                template="plotly_dark",
            )
            fig_ret.update_layout(yaxis_range=[0, 1.05], height=320)
            st.plotly_chart(fig_ret, width="stretch")
        else:
            st.info("No retrieval relevance labels available.")

    with col_d:
        st.subheader("Faithfulness, Citation & Answer Accuracy")
        qual_cols = [
            c
            for c in ("answer_accuracy", "citation_accuracy", "faithfulness")
            if c in df and df[c].notna().any()
        ]
        if qual_cols:
            df_qual = df.melt(
                id_vars=["pipeline_name"],
                value_vars=qual_cols,
                var_name="Metric",
                value_name="Score",
            ).dropna()
            fig_qual = px.bar(
                df_qual,
                x="pipeline_name",
                y="Score",
                color="Metric",
                barmode="group",
                text_auto=".2f",
                template="plotly_dark",
            )
            fig_qual.update_layout(yaxis_range=[0, 1.05], height=320)
            st.plotly_chart(fig_qual, width="stretch")
        else:
            st.info("No quality metrics recorded.")

    st.subheader("Latency Breakdown (ms)")
    lat_cols = [
        c
        for c in (
            "avg_retrieval_ms",
            "avg_reranking_ms",
            "avg_heuristic_security_ms",
            "avg_llm_security_ms",
            "avg_generation_ms",
            "avg_validation_ms",
        )
        if c in df
    ]
    if lat_cols:
        df_lat = df.melt(
            id_vars=["pipeline_name"],
            value_vars=lat_cols,
            var_name="Stage",
            value_name="Latency (ms)",
        )
        fig_lat = px.bar(
            df_lat,
            x="pipeline_name",
            y="Latency (ms)",
            color="Stage",
            barmode="stack",
            template="plotly_dark",
        )
        fig_lat.update_layout(height=340)
        st.plotly_chart(fig_lat, width="stretch")

    with st.expander("Recorded Experiment Configuration"):
        st.json(exp["config"])

