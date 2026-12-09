"""Answer generation service shared across Naive, Advanced, and RAGShield pipelines."""

from __future__ import annotations

from database.models import CitationEntry, RetrievedChunk
from generation.citation_manager import build_citations
from generation.gemini_client import GeminiClient, GenerationOutput
from security.secure_prompt import BuiltPrompt


class AnswerGenerator:
    """Coordinates prompt execution via GeminiClient and citation extraction."""

    def __init__(self, gemini_client: GeminiClient) -> None:
        self.client = gemini_client

    def generate(
        self,
        prompt: BuiltPrompt,
        context_chunks: list[RetrievedChunk],
    ) -> tuple[GenerationOutput, list[CitationEntry]]:
        """Execute LLM generation and extract structured citations."""
        output = self.client.generate_text(
            prompt=prompt.user_prompt,
            system_instruction=prompt.system_instruction,
            task_hint="rag_generation",
        )
        citations = build_citations(output.text, context_chunks)
        return output, citations

