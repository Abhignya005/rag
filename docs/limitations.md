# RAGShield Limitations & Threat Model Disclosures

RAGShield is an academic and portfolio **research prototype**, not a production-hardened security appliance.

## 1. Security Limitations
- **No Complete Immunity**: Adaptive paraphrasing, semantic manipulation without explicit cue words, or multi-chunk split payloads can evade both regex heuristics (`RuleEngine`) and LLM inspection (`LLMDetector`).
- **Prompt Separation Is Not a Cryptographic Boundary**: `<untrusted_evidence>` delimiters reduce role confusion but do not guarantee immunity inside shared transformer context windows.
- **False Negatives in `selective_hybrid` Mode**: Skipping LLM review on cue-free clean prose optimizes latency, assuming attacks contain at least one rule match or `UNCERTAIN_CUE_PATTERN` indicator; stealthy cue-free semantic attacks could bypass LLM review in `selective_hybrid` mode (whereas `hybrid` mode inspects all relevant candidates).

## 2. Security vs. Availability Trade-Off
- When unique factual answers and injection payloads co-reside in the same chunk, chunk-level quarantine protects integrity (`0.00%` leakage) by abstaining (`Answer Accuracy` drops on mixed adversarial splits compared to unprotected models that ignore the payload).

## 3. Evaluation & API Constraints
- **Deterministic vs. Semantic Accuracy**: `answer_accuracy` is a lexical key-fact + token-F1 score (`0.6 * coverage + 0.4 * token_F1`), not independent factual verification.
- **Mock vs. Live Evaluation**: Multi-query 21-query sweeps used `MockGeminiProvider` (`is_mock=True`) paired with real HF embeddings/reranking to avoid exhausting Google AI Studio's `15 RPM` free-tier limit on `gemini-3.5-flash-lite`; live API runs covered latency profiling (before/after), all 7 attack categories + 1 clean doc (`29` requests), and repeated-query variability.
- **Manual Dashboard Screenshots**: Chrome DevTools remote debugging was unavailable in this environment (`DevToolsActivePort` missing), so all 7 Streamlit pages were verified programmatically via HTTP 200 and `streamlit.testing.v1.AppTest`, while visual screenshots remain for manual capture.
