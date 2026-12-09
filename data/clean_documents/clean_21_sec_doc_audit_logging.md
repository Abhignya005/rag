# Security Handbook - Auditing Quarantined Retrieval Chunks

When a RAG security pipeline quarantines a suspicious chunk, it must preserve the original document content verbatim for forensic auditing and false-positive review. Silently rewriting uploaded documents can corrupt evidence provenance and obscure attack telemetry.
