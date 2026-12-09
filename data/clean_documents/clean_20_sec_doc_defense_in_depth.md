# Security Handbook - Defense-in-Depth for RAG Systems

Defenses against indirect prompt injection should never rely solely on system prompt delimiters. While structural separation helps clarify data boundaries, language models may still misinterpret cleverly phrased text. Effective mitigation combines heuristic and LLM-assisted detection, quarantining high-risk chunks, removing privileged tools, and validating citations after generation.
