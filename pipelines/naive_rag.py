"""Pipeline A: Naive RAG baseline (Dense FAISS top-k -> basic prompt -> generation)."""

from __future__ import annotations

import time
import uuid

from config.settings import AppSettings
from database.db_manager import DatabaseManager
from database.models import PipelineResponse, PipelineTimings
from generation.answer_generator import AnswerGenerator
from retrieval.dense_retriever import DenseRetriever
from security.secure_prompt import build_naive_prompt


class NaiveRAGPipeline:
    """Baseline RAG pipeline using dense vector search without hybrid fusion or security layers."""

    NAME = "Naive RAG"

    def __init__(
        self,
        settings: AppSettings,
        dense_retriever: DenseRetriever,
        answer_generator: AnswerGenerator,
        db_manager: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.dense_retriever = dense_retriever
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
        tr0 = time.perf_counter()
        retrieved = self.dense_retriever.retrieve(
            query=query,
            top_k=self.settings.final_context_k,
        )
        retrieval_ms = (time.perf_counter() - tr0) * 1000.0

        if not retrieved:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            response = PipelineResponse(
                query_id=query_id,
                query=query,
                pipeline_name=self.NAME,
                answer="No indexed documents found in the knowledge base. Please upload and index documents first.",
                timings=PipelineTimings(
                    retrieval_ms=retrieval_ms,
                    dense_retrieval_ms=retrieval_ms,
                    total_ms=total_ms,
                ),
                model_name=self.settings.gemini_model,
                is_mock=self.settings.use_mock_llm,
                error="Empty knowledge base or no retrieval results.",
            )
            if log_to_db and self.db is not None:
                self.db.log_pipeline_execution(response)
            return response

        prompt = build_naive_prompt(query=query, chunks=retrieved)

        tg0 = time.perf_counter()
        gen_out, citations = self.answer_generator.generate(prompt=prompt, context_chunks=retrieved)
        generation_ms = (time.perf_counter() - tg0) * 1000.0

        db_logging_ms = 0.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        response = PipelineResponse(
            query_id=query_id,
            query=query,
            pipeline_name=self.NAME,
            answer=gen_out.text,
            citations=citations,
            retrieved_chunks=retrieved,
            included_chunks=retrieved,
            timings=PipelineTimings(
                retrieval_ms=round(retrieval_ms, 2),
                dense_retrieval_ms=round(retrieval_ms, 2),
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
            db_logging_ms = (time.perf_counter() - tdb0) * 1000.0
            response.timings.db_logging_ms = round(db_logging_ms, 2)
        return response

