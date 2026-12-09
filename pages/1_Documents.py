"""Page 2 – Document Management: Upload, validate, preview, inspect, and delete documents."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.document_loader import DocumentValidationError, DuplicateDocumentError
from evaluation.benchmark import ingest_benchmark_corpus
from ui_helpers import (
    apply_theme,
    display_untrusted_text,
    get_data_dir,
    get_runtime,
    render_sidebar_status,
)

apply_theme("Document Management")
runtime = get_runtime()
render_sidebar_status(runtime)

st.title("📄 Document Management & Knowledge Base")
st.caption(
    "All uploaded files are treated as untrusted data. Content is never executed and external links are never followed."
)

col_upload, col_bench = st.columns([1.4, 1.0])

with col_upload:
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or Markdown files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Ingest & Index Uploaded Files", type="primary", disabled=not uploaded_files):
        for uf in uploaded_files:
            try:
                content = uf.read()
                res = runtime.ingestion.ingest_bytes(filename=uf.name, content=content)
                st.success(
                    f"Indexed **{res.document.filename}** (`{res.document.doc_id}`, "
                    f"{res.document.chunk_count} chunks)."
                )
            except DuplicateDocumentError as exc:
                st.warning(str(exc))
            except DocumentValidationError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected ingestion error for '{uf.name}': {exc}")

with col_bench:
    st.subheader("Synthetic Benchmark Corpus")
    st.markdown(
        "Load the built-in synthetic benchmark corpus (22 clean + 20 adversarial markdown documents) "
        "into the active knowledge base for interactive testing."
    )
    if st.button("Load Synthetic Benchmark Corpus"):
        with st.spinner("Ingesting and indexing synthetic benchmark documents..."):
            try:
                count = ingest_benchmark_corpus(runtime, get_data_dir())
                st.success(f"Synchronized {count} synthetic benchmark documents into the knowledge base.")
            except Exception as exc:
                st.error(f"Failed to load benchmark corpus: {exc}")

    if st.button("Rebuild FAISS & BM25 Indexes"):
        total = runtime.ingestion.rebuild_indexes()
        st.success(f"Rebuilt FAISS and BM25 indexes with {total} total chunks.")

st.divider()
st.subheader("Indexed Documents")
docs = runtime.db.list_documents()

if not docs:
    st.info("Knowledge base is empty. Upload files above or load the synthetic benchmark corpus.")
else:
    df = pd.DataFrame(
        [
            {
                "Doc ID": d.doc_id,
                "Filename": d.filename,
                "Type": d.file_type.upper(),
                "Size (bytes)": d.file_size,
                "Pages": d.page_count,
                "Chunks": d.chunk_count,
                "SHA-256 (prefix)": d.doc_hash[:12],
                "Uploaded": d.upload_timestamp,
            }
            for d in docs
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Inspect or Delete Document")
    doc_options = {f"{d.filename} ({d.doc_id})": d for d in docs}
    selected_label = st.selectbox("Select document", list(doc_options.keys()))
    selected_doc = doc_options[selected_label]

    c_info, c_del = st.columns([3, 1])
    with c_info:
        st.write(
            f"**Source**: `{selected_doc.source}` | **SHA-256**: `{selected_doc.doc_hash}` | "
            f"**Chunks**: `{selected_doc.chunk_count}`"
        )
    with c_del:
        if st.button("Delete Selected Document", type="secondary"):
            if runtime.ingestion.delete_document(selected_doc.doc_id):
                st.success(f"Deleted `{selected_doc.filename}` and rebuilt indexes.")
                st.rerun()
            else:
                st.error("Document could not be deleted.")

    chunks = runtime.db.get_chunks_by_doc_id(selected_doc.doc_id)
    for chunk in chunks[:15]:
        with st.expander(
            f"Chunk {chunk.chunk_id} | Index {chunk.chunk_index} | Page {chunk.page_number or 'N/A'}"
        ):
            display_untrusted_text(chunk.chunk_text, label="Stored Chunk Text")

