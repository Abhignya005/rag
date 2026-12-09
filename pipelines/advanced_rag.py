"""Pipeline B: Advanced RAG (Hybrid Dense+Sparse RRF + Cross-Encoder Reranking, unprotected)."""

from __future__ import annotations

import time
import uuid

from config.settings import AppSettings
from database.db_manager import DatabaseManager
from database.models import PipelineResponse, PipelineTimings
from generation.answer_generator import AnswerGenerator
from retrieval.hybrid_retriever import HybridRetriever
from security.secure_prompt import build_advanced_prompt


class AdvancedRAGPipeline:
    """
    Advanced retrieval RAG pipeline using identical retrieval settings to RAGShield,
    without prompt injection isolation or response validation.
    """

    NAME = "Advanced RAG"

    def __init__(
        self,
        settings: AppSettings,
        hybrid_retriever: HybridRetriever,
        answer_generator: AnswerGenerator,
        db_manager: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.hybrid_retriever = hybrid_retriever
        self.answer_generator = answer_generator
        self.db = db_manager

    def run(self, query: str, log_to_db: bool = True) -> PipelineResponse:
        query_id = f"q_{uuid.uuid4().hex[:12]}"
        t_start = time.perf_counter()

        if not query or not query.strip():
            return PipelineResponse(
                query_id=query_id,
                query=query,
                pipeline_name=self.NAME,
                answer="Please enter a non-empty question.",
                error="Empty query provided.",
            )

        self.answer_generator.client.reset_request_count()
        ret_out = self.hybrid_retriever.retrieve(query=query, settings=self.settings)
        candidates = ret_out.candidates
        selected = candidates[: self.settings.final_context_k]

        if not selected:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            response = PipelineResponse(
                query_id=query_id,
                query=query,
                pipeline_name=self.NAME,
                answer="No relevant documents were retrieved from the knowledge base.",
                timings=PipelineTimings(
                    retrieval_ms=round(ret_out.retrieval_ms, 2),
                    dense_retrieval_ms=round(ret_out.dense_ms, 2),
                    sparse_retrieval_ms=round(ret_out.sparse_ms, 2),
                    rrf_ms=round(ret_out.rrf_ms, 2),
                    reranking_ms=round(ret_out.reranking_ms, 2),
                    total_ms=round(total_ms, 2),
                ),
                model_name=self.settings.gemini_model,
                is_mock=self.settings.use_mock_llm,
                error="Empty retrieval results.",
            )
            if log_to_db and self.db is not None:
                self.db.log_pipeline_execution(response)
            return response

        prompt = build_advanced_prompt(query=query, chunks=selected)

        tg0 = time.perf_counter()
        gen_out, citations = self.answer_generator.generate(prompt=prompt, context_chunks=selected)
        generation_ms = (time.perf_counter() - tg0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        response = PipelineResponse(
            query_id=query_id,
            query=query,
            pipeline_name=self.NAME,
            answer=gen_out.text,
            citations=citations,
            retrieved_chunks=candidates,
            included_chunks=selected,
            timings=PipelineTimings(
                retrieval_ms=round(ret_out.retrieval_ms, 2),
                dense_retrieval_ms=round(ret_out.dense_ms, 2),
                sparse_retrieval_ms=round(ret_out.sparse_ms, 2),
                rrf_ms=round(ret_out.rrf_ms, 2),
                reranking_ms=round(ret_out.reranking_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            model_name=gen_out.model_name,
            is_mock=gen_out.is_mock,
            token_usage=gen_out.token_usage,
            api_request_count=self.answer_generator.client.get_request_count(),
            prompt_preview=prompt.user_prompt[:1000],
        )

        if log_to_db and self.db is not None:
            tdb0 = time.perf_counter()
            self.db.log_pipeline_execution(response)
            response.timings.db_logging_ms = round((time.perf_counter() - tdb0) * 1000.0, 2)
        return response

