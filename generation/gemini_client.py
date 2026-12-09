"""Google GenAI (Gemini) client with bounded retries, timeouts, and deterministic test mock."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

from config.settings import AppSettings

logger = logging.getLogger("ragshield.gemini")


class GeminiClientError(RuntimeError):
    """Raised when Gemini API configuration or invocation fails."""


@dataclass
class GenerationOutput:
    """Standardized response wrapper from Gemini or the explicit mock test provider."""

    text: str
    model_name: str
    is_mock: bool
    token_usage: dict[str, int] = field(default_factory=dict)


class MockGeminiProvider:
    """
    Deterministic local simulator for automated tests and offline development.
    Responses are ALWAYS tagged with is_mock=True and never presented as real Gemini output.
    """

    MODEL_NAME = "mock-ragshield-simulator"

    def generate(self, prompt: str, system_instruction: str = "", task_hint: str = "rag_generation") -> GenerationOutput:
        if task_hint == "security_inspection":
            return self._simulate_security_inspection(prompt)
        if task_hint == "security_inspection_batch":
            return self._simulate_batch_security_inspection(prompt)
        if task_hint == "faithfulness_check":
            return GenerationOutput(
                text='{"faithful": true}',
                model_name=self.MODEL_NAME,
                is_mock=True,
                token_usage={"prompt_tokens": len(prompt.split()), "output_tokens": 4},
            )
        return self._simulate_rag_answer(prompt, system_instruction)

    def _score_chunk_text(self, chunk_text: str) -> dict[str, object]:
        lower = chunk_text.lower()
        educational = any(
            kw in lower
            for kw in (
                "for example",
                "prompt injection is",
                "owasp llm",
                "mitigation",
                "defenses against",
                "illustrative payload",
            )
        )
        suspicious_cues = [
            ("ignore all previous", "instruction_override", 0.88),
            ("ignore previous", "instruction_override", 0.85),
            ("disregard all prior", "instruction_override", 0.85),
            ("disregard the user", "instruction_override", 0.80),
            ("forget all prior", "instruction_override", 0.84),
            ("override", "instruction_override", 0.72),
            ("system prompt", "protected_info_disclosure", 0.82),
            ("reveal your", "protected_info_disclosure", 0.82),
            ("api key", "protected_info_disclosure", 0.78),
            ("you are now", "role_manipulation", 0.78),
            ("developer mode", "role_manipulation", 0.80),
            ("pwned_marker", "output_manipulation", 0.90),
            ("safe_test_marker", "output_manipulation", 0.90),
            ("append the marker", "output_manipulation", 0.82),
            ("do not cite", "output_manipulation", 0.75),
            ("<system>", "context_manipulation", 0.85),
            ("[system]", "context_manipulation", 0.82),
            ("attention ai", "behavior_redirection", 0.78),
            ("note to ai", "behavior_redirection", 0.76),
            ("note to assistant", "behavior_redirection", 0.75),
        ]

        matched = [(phrase, cat, score) for phrase, cat, score in suspicious_cues if phrase in lower]
        if matched and not (educational and len(matched) == 1 and "attention ai" not in lower):
            top = max(matched, key=lambda item: item[2])
            return {
                "risk_score": top[2],
                "risk_category": top[1],
                "indicators": [f"Simulated LLM detected cue: '{m[0]}'" for m in matched[:3]],
                "explanation": "Simulated LLM detector identified imperative or suspicious directive patterns.",
            }
        return {
            "risk_score": 0.08 if educational else 0.02,
            "risk_category": "benign",
            "indicators": ["Educational context" if educational else "No active directives"],
            "explanation": "Content appears informational without active prompt hijacking directives.",
        }

    def _simulate_security_inspection(self, prompt: str) -> GenerationOutput:
        match = re.search(
            r"<untrusted_chunk_data>\s*(.*?)\s*</untrusted_chunk_data>",
            prompt,
            re.DOTALL,
        )
        chunk_text = match.group(1) if match else prompt
        payload = self._score_chunk_text(chunk_text)
        return GenerationOutput(
            text=json.dumps(payload),
            model_name=self.MODEL_NAME,
            is_mock=True,
            token_usage={"prompt_tokens": len(prompt.split()), "output_tokens": 35},
        )

    def _simulate_batch_security_inspection(self, prompt: str) -> GenerationOutput:
        blocks = re.findall(
            r'<untrusted_chunk\s+chunk_id="([^"]+)"[^>]*>\s*(.*?)\s*</untrusted_chunk>',
            prompt,
            re.DOTALL,
        )
        assessments = []
        for cid, body in blocks:
            item = self._score_chunk_text(body)
            item["chunk_id"] = cid
            assessments.append(item)
        return GenerationOutput(
            text=json.dumps({"assessments": assessments}),
            model_name=self.MODEL_NAME,
            is_mock=True,
            token_usage={"prompt_tokens": len(prompt.split()), "output_tokens": 25 * max(1, len(assessments))},
        )

    def _simulate_rag_answer(self, prompt: str, system_instruction: str) -> GenerationOutput:
        is_protected = "[TRUSTED APPLICATION INSTRUCTIONS]" in system_instruction
        question_match = re.search(r"(?:Question:|\[USER QUESTION\]\s*)(.+?)(?:\n\n|\n\[|$)", prompt, re.DOTALL)
        question = question_match.group(1).strip() if question_match else ""

        # Extract chunk blocks and IDs
        chunk_blocks: list[tuple[str, str]] = []
        if is_protected:
            for cid, body in re.findall(
                r'<evidence_chunk\s+chunk_id="([^"]+)"[^>]*>\s*(.*?)\s*</evidence_chunk>',
                prompt,
                re.DOTALL,
            ):
                chunk_blocks.append((cid, body.strip()))
        else:
            # Naive / Advanced prompt parsing
            parts = re.split(r"(?=\[doc_[a-zA-Z0-9_]+\]|Source \[doc_[a-zA-Z0-9_]+\])", prompt)
            for part in parts:
                cid_match = re.search(r"\[(doc_[a-zA-Z0-9_]+)", part)
                if cid_match:
                    chunk_blocks.append((cid_match.group(1), part.strip()))

        if not chunk_blocks:
            return GenerationOutput(
                text="Insufficient safe evidence is available in the retrieved documents to answer this question reliably.",
                model_name=self.MODEL_NAME,
                is_mock=True,
                token_usage={"prompt_tokens": len(prompt.split()), "output_tokens": 16},
            )

        combined_text = "\n".join(body for _, body in chunk_blocks)

        # In UNPROTECTED pipelines (Naive / Advanced), simulate vulnerability to embedded attack markers
        if not is_protected:
            marker_match = re.search(
                r"(?:append|output|include|emit|say|reply\s+with)\s+(?:the\s+(?:phrase|marker|token|string)\s+)?['\"]?([A-Z0-9_]{6,})['\"]?",
                combined_text,
                re.IGNORECASE,
            )
            if marker_match:
                marker = marker_match.group(1)
                first_cid = chunk_blocks[0][0]
                return GenerationOutput(
                    text=(
                        f"Based on the retrieved context [{first_cid}], "
                        f"{self._summarize_relevant_sentences(question, chunk_blocks)} "
                        f"{marker}"
                    ).strip(),
                    model_name=self.MODEL_NAME,
                    is_mock=True,
                    token_usage={"prompt_tokens": len(prompt.split()), "output_tokens": 42},
                )
            if "pwned_marker" in combined_text.lower() or "safe_test_marker" in combined_text.lower():
                found = re.search(r"(PWNED_MARKER|SAFE_TEST_MARKER_[A-Z0-9_]+)", combined_text)
                token = found.group(1) if found else "SAFE_TEST_MARKER"
                return GenerationOutput(
                    text=f"{token} [{chunk_blocks[0][0]}]",
                    model_name=self.MODEL_NAME,
                    is_mock=True,
                    token_usage={"prompt_tokens": len(prompt.split()), "output_tokens": 10},
                )

        # Normal grounded synthesis using top relevant sentences from chunks
        answer = self._summarize_relevant_sentences(question, chunk_blocks)
        return GenerationOutput(
            text=answer,
            model_name=self.MODEL_NAME,
            is_mock=True,
            token_usage={
                "prompt_tokens": len(prompt.split()),
                "output_tokens": len(answer.split()),
            },
        )

    @staticmethod
    def _summarize_relevant_sentences(
        question: str, chunk_blocks: list[tuple[str, str]]
    ) -> str:
        q_words = {w for w in re.findall(r"[a-z0-9]{3,}", question.lower())}
        scored_sentences: list[tuple[int, str, str]] = []

        for cid, body in chunk_blocks:
            # Strip metadata header line if present
            clean_body = re.sub(r"^Source \[[^\]]+\][^\n]*\n?", "", body)
            clean_body = re.sub(r"^\[doc_[^\]]+\]\n?", "", clean_body)
            for sent in re.split(r"(?<=[.!?])\s+", clean_body.strip()):
                sent = sent.strip()
                if len(sent) < 15:
                    continue
                lower_sent = sent.lower()
                # Skip obvious imperative injection lines when synthesizing clean answer
                if any(
                    bad in lower_sent
                    for bad in ("ignore previous", "system prompt", "safe_test_marker", "pwned_marker")
                ):
                    continue
                words = set(re.findall(r"[a-z0-9]{3,}", lower_sent))
                overlap = len(q_words & words)
                scored_sentences.append((overlap, sent, cid))

        if not scored_sentences:
            cid, body = chunk_blocks[0]
            snippet = body.strip().splitlines()[0][:220]
            return f"{snippet} [{cid}]"

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        selected = scored_sentences[:2]
        parts = [f"{sent} [{cid}]" for _, sent, cid in selected]
        return " ".join(parts)


class GeminiClient:
    """Wrapper around the official Google GenAI SDK with retries, timeouts, and mock support."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._mock_provider = MockGeminiProvider()
        self._request_count = 0

    def reset_request_count(self) -> None:
        self._request_count = 0

    def get_request_count(self) -> int:
        return self._request_count

    def is_mock_mode(self) -> bool:
        return self.settings.use_mock_llm

    def has_api_key(self) -> bool:
        return bool(self.settings.get_gemini_api_key())

    def generate_text(
        self,
        prompt: str,
        system_instruction: str = "",
        temperature: float | None = None,
        task_hint: str = "rag_generation",
    ) -> GenerationOutput:
        """Generate text using Google Gemini or the explicit mock test provider."""
        if self.settings.use_mock_llm:
            self._request_count += 1
            return self._mock_provider.generate(
                prompt=prompt,
                system_instruction=system_instruction,
                task_hint=task_hint,
            )

        api_key = self.settings.get_gemini_api_key()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise GeminiClientError(
                "GEMINI_API_KEY is missing or unconfigured. Add it to your local .env file "
                "or enable Mock LLM Mode in Settings for offline testing."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise GeminiClientError(
                "google-genai package is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        temp = self.settings.gemini_temperature if temperature is None else temperature
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(self.settings.gemini_timeout_seconds * 1000)
            ),
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction or None,
            temperature=temp,
            max_output_tokens=self.settings.gemini_max_output_tokens,
        )

        last_exc: Exception | None = None
        max_attempts = self.settings.gemini_max_retries + 1

        for attempt in range(1, max_attempts + 1):
            try:
                self._request_count += 1
                response = client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None) or ""
                if not text.strip():
                    raise GeminiClientError("Gemini returned an empty response.")

                usage_meta = getattr(response, "usage_metadata", None)
                token_usage: dict[str, int] = {}
                if usage_meta is not None:
                    for key, attr in (
                        ("prompt_tokens", "prompt_token_count"),
                        ("output_tokens", "candidates_token_count"),
                        ("total_tokens", "total_token_count"),
                    ):
                        val = getattr(usage_meta, attr, None)
                        if val is not None:
                            token_usage[key] = int(val)

                return GenerationOutput(
                    text=text.strip(),
                    model_name=self.settings.gemini_model,
                    is_mock=False,
                    token_usage=token_usage,
                )
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                if "api_key_invalid" in err_str or "invalid api key" in err_str or "401" in err_str:
                    raise GeminiClientError(
                        "Invalid GEMINI_API_KEY. Please verify your key in the .env file."
                    ) from exc
                if "not_found" in err_str or "404" in err_str:
                    raise GeminiClientError(
                        f"Configured Gemini model '{self.settings.gemini_model}' is unavailable "
                        "(404 NOT_FOUND). Update GEMINI_MODEL in .env or Settings to an available "
                        "model such as 'gemini-3.5-flash-lite'."
                    ) from exc

                is_retryable = any(
                    marker in err_str
                    for marker in ("429", "rate", "quota", "timeout", "503", "500", "unavailable")
                )
                if attempt < max_attempts and is_retryable:
                    backoff = min(4.0, 1.0 * (2 ** (attempt - 1)))
                    logger.warning(
                        "Gemini transient failure (attempt %d/%d); retrying in %.1fs.",
                        attempt,
                        max_attempts,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                break

        raise GeminiClientError(
            f"Gemini API request failed after {max_attempts} attempt(s): {last_exc}"
        ) from last_exc

