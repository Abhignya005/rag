# RAGShield Limitations & Threat Model Disclosures

RAGShield is an academic and portfolio **research prototype**, not a production-hardened security appliance. Users and reviewers should account for the following limitations:

## 1. No Complete Immunity to Prompt Injection

- **Heuristic & LLM Detector False Negatives**: Novel phrasing, subtle social engineering, multi-chunk split payloads, or unseen encodings can evade both regex heuristics (`RuleEngine`) and LLM-assisted inspection (`LLMDetector`).
- **Prompt Separation Is Not a Hard Security Boundary**: LLMs process system instructions and retrieved evidence in the same token stream. Explicit `<untrusted_evidence>` delimiters reduce confusion but cannot guarantee immunity on their own.

## 2. False Positives on Legitimate Security Content

- Documents that discuss cybersecurity attacks, red-teaming examples, or OWASP LLM vulnerabilities naturally contain phrases like `"ignore previous instructions"`.
- Although `RuleEngine` applies an educational-context heuristic discount when descriptive framing is detected without active imperatives, benign documents can still be flagged as medium or high risk depending on threshold settings—increasing the **False Positive Rate** and **Abstention Rate**.

## 3. Risk Scores Are Not Calibrated Probabilities

- Heuristic scores in `[0.0, 1.0]` reflect rule weights and model judgment heuristics. They must **not** be interpreted as calibrated statistical probabilities of maliciousness.

## 4. Evaluation & Synthetic Benchmark Constraints

- **Deterministic vs. Semantic Metrics**: Token-F1 and key-fact coverage deterministically evaluate lexical alignment with reference answers, which may penalize valid paraphrases.
- **Synthetic Corpus Bias**: The 42-query benchmark uses synthetic fictional enterprises and explicit harmless markers (`SAFE_TEST_MARKER_*`). Real-world attacks may be stealthier, multi-turn, or semantic rather than marker-based.
- **Mock Simulator Limitations**: When `USE_MOCK_LLM=true` (used for offline testing without an API key), responses come from `MockGeminiProvider` and simulate expected vulnerabilities/defenses deterministically. Mock results are always tagged `is_mock=True` and must never be reported as live Gemini empirical results.

## 5. Operational & Infrastructure Scope

- Single-node local SQLite + FAISS storage is designed for local experimentation and small-to-medium document collections, not multi-tenant distributed deployment.
- Rebuilding indexes after document deletion re-embeds persisted chunks, which scales linearly with corpus size.

