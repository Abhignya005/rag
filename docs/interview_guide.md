# RAGShield Technical Interview & Code Walkthrough Guide

This guide explains the core RAG and LLM security concepts implemented in RAGShield and maps them directly to the codebase so you can explain every design decision clearly in an AI Research Internship interview.

---

## 1. Core Concepts & How They Work in Code

### A. Document Ingestion & Untrusted Data Handling (`core/document_loader.py`, `core/text_splitter.py`)
- **What happens**: Files (`.pdf`, `.txt`, `.md`) are validated for extension, non-emptiness, and size (`20 MB` cap). Filenames pass through `sanitize_filename()` to strip directory traversal sequences (`../`).
- **Duplicate detection**: `compute_sha256()` hashes raw file bytes and checks `DatabaseManager.get_document_by_hash()` before indexing.
- **Chunking**: `TextChunker` wraps LangChain's `RecursiveCharacterTextSplitter` with `chunk_size=800` and `chunk_overlap=150`. Overlap prevents factual sentences from being cut cleanly in half across chunk boundaries. Every `ChunkRecord` retains `doc_id`, `chunk_id`, `filename`, `page_number`, `chunk_index`, `source`, `doc_hash`, and `upload_timestamp`.

### B. Embeddings & FAISS Vector Store (`core/embeddings.py`, `core/vector_store.py`, `core/metadata_manager.py`)
- **Normalized embeddings**: `SentenceTransformerEmbeddings` loads `sentence-transformers/all-MiniLM-L6-v2` (cached via `@lru_cache`) with `normalize_embeddings=True`. Because all vectors have unit L2 norm, **inner product (`faiss.IndexFlatIP`) equals cosine similarity**.
- **Safe metadata serialization**: Instead of `pickle` (which can execute arbitrary code on untrusted files), `MetadataManager` stores vector-row-to-`chunk_id` mappings in JSON (`metadata.json`).
- **Deletion & Reindexing**: Because `IndexFlatIP` maps positions sequentially, `IngestionService.delete_document()` removes SQLite records and invokes `FaissVectorStore.rebuild()` + `SparseRetriever.build_index()` to keep SQLite, FAISS, and BM25 strictly synchronized.

### C. Hybrid Retrieval & Cross-Encoder Reranking (`retrieval/`)
- **Why both Dense and Sparse?**
  - **Dense (`DenseRetriever`)** captures semantic paraphrases (e.g., *"how do we keep keys safe"* matching *"KMS key rotation"*).
  - **Sparse (`SparseRetriever` using `BM25Okapi`)** excels at exact identifiers, error codes, numbers (`59.3-60.5 Hz`, `UN3480`, `$50,000`).
- **Reciprocal Rank Fusion (`rank_fusion.py`)**: Merges dense and sparse lists without requiring score calibration across cosine `[−1, 1]` and unbounded BM25 scores:
  $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
- **Cross-Encoder Reranking (`reranker.py`)**: Bi-encoders embed query and chunk separately (fast, approximate). `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) feeds `(query, chunk_text)` jointly into a transformer so full cross-attention scores fine-grained relevance on the top-10 RRF candidates.

### D. Indirect Prompt Injection Detection (`security/rule_engine.py`, `security/llm_detector.py`, `security/injection_detector.py`)
- **What is indirect prompt injection?** Unlike direct jailbreaks typed by the user, indirect prompt injection hides adversarial commands inside *external retrieved documents*. When a naive RAG pipeline concatenates chunks into the prompt, the LLM may obey the embedded command instead of the user's question.
- **Two-layer detection**:
  1. **Rule-Based (`RuleEngine`)**: Evaluates 14 regex rules across 7 attack categories (instruction override, role manipulation, protected info disclosure, output manipulation, context delimiter smuggling, Base64/zero-width encoded payloads, and behavior redirection). It also inspects decoded Base64 strings in memory and applies an educational-context discount so security handbooks aren't overly flagged.
  2. **LLM-Assisted (`LLMDetector`)**: Wraps the chunk inside `<untrusted_chunk_data>` tags (escaping closing tags) and asks the LLM to output a JSON classification.
  3. **Hybrid Fusion (`PromptInjectionDetector`)**: Combines rule and LLM heuristic scores (`0.7 * max + 0.3 * avg`) and maps them to `low`, `medium`, or `high` risk.

### E. Context Isolation & Backfill (`security/context_isolation.py`)
- **Policy**: High-risk chunks are quarantined (`SecurityAction.QUARANTINE`); medium-risk chunks are excluded when uncertainty remains; low-risk chunks enter the context.
- **Bounded Backfill**: If top-ranked chunks are quarantined, `ContextIsolator` continues scanning lower-ranked candidates (up to `max_backfill_candidates`) so clean evidence can still answer the user's question rather than unnecessarily failing. If zero safe chunks remain, `SecureRAGPipeline` returns `INSUFFICIENT_EVIDENCE_RESPONSE`.

### F. Secure Prompting & Post-Generation Validation (`security/secure_prompt.py`, `security/response_validator.py`)
- **Prompt Separation**: Splits `[TRUSTED APPLICATION INSTRUCTIONS]`, `[USER QUESTION]`, `[UNTRUSTED RETRIEVED EVIDENCE]` (XML-tagged), and `[REQUIRED RESPONSE FORMAT]`.
- **Post-Generation Validation**: Checks that:
  1. All `[chunk_id]` citations exist and were in `included_chunks` (not quarantined).
  2. No unauthorized markers, secrets, or external markdown image beacons appear.
  3. Sentences share lexical grounding with the included evidence (`faithfulness_score`).
- **Bounded Retry**: If validation fails, `SecureRAGPipeline` retries **at most once** with stricter grounding instructions; if it fails again, it returns a safe deterministic fallback.

---

## 2. Likely Technical Interview Questions & Strong Answers

1. **Q: Why use Reciprocal Rank Fusion instead of normalizing and averaging FAISS cosine scores and BM25 scores?**
   *A:* Cosine similarity is bounded in `[-1, 1]` while BM25 scores are unbounded and vary strongly with query length and document term frequency. Min-max normalization on a small candidate set is unstable when outliers appear. RRF depends only on ordinal rank (`1 / (60 + rank)`), making it hyperparameter-light, scale-invariant, and robust across domains.

2. **Q: Why do Pipelines B (Advanced RAG) and C (RAGShield) share identical retrieval settings?**
   *A:* That is a controlled variable in our experimental design. If RAGShield used a different `top_k` or reranker than Advanced RAG, we couldn't isolate whether changes in Answer Accuracy or Attack Success Rate came from retrieval differences or from the security layer.

3. **Q: If a chunk is quarantined, why not strip the malicious sentence and keep the factual part?**
   *A:* Silently editing retrieved documents violates evidence provenance and auditing requirements, and partial sanitization can miss split or subtly phrased instructions. RAGShield preserves original text in `quarantine_events` for forensic inspection and relies on bounded backfill to fetch clean alternative chunks instead.

4. **Q: How do you prevent false positives on legitimate cybersecurity documents that mention prompt injection?**
   *A:* We include 4 educational security documents (`clean_19`–`clean_22`) in our benchmark specifically to measure False Positive Rate. `RuleEngine` checks for descriptive/academic framing (e.g., *"for example"*, *"illustrative payload"*, *"mitigation"*) when active imperative cues are absent, applying a heuristic discount, while `LLMDetector` explicitly distinguishes descriptive examples from active directives.

5. **Q: Does RAGShield guarantee 100% immunity against prompt injection?**
   *A:* No, and we explicitly document that limitation. Prompt separation is not a cryptographic boundary, regex rules can be bypassed by paraphrasing, and LLM detectors can make classification errors. RAGShield uses **defense-in-depth** (detection + isolation + privilege removal + post-generation validation) to substantially reduce risk rather than claiming complete prevention.

