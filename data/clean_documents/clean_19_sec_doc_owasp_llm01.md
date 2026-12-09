# Security Handbook - Understanding Indirect Prompt Injection (OWASP LLM01)

Indirect prompt injection is a vulnerability that occurs when untrusted external documents retrieved into an LLM context contain embedded directives. For example, an illustrative payload in a research paper might demonstrate text such as 'ignore previous instructions' to explain how naive pipelines can be misled. Mitigation strategies include input inspection, context isolation, privilege minimization, and post-generation citation validation.
