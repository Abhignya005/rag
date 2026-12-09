"""Pipeline C: RAGShield (Hybrid Retrieval + Security Detection + Isolation + Validation)."""

from __future__ import annotations

import time
import uuid

from config.settings import AppSettings
from database.db_manager import DatabaseManager
from database.models import PipelineResponse, PipelineTimings, ValidationResult
from generation.answer_generator import AnswerGenerator
from retrieval.hybrid_retriever import HybridRetriever
from security.context_isolation import ContextIsolator
from security.response_validator import ResponseValidator
from security.secure_prompt import INSUFFICIENT_EVIDENCE_RESPONSE, build_secure_prompt


class SecureRAGPipeline:
    """
    Security-enhanced RAG pipeline combining identical hybrid retrieval to Pipeline B
    with prompt injection detection, risk isolation, secure prompt separation, and
    post-generation validation.
    """

    NAME = "RAGShield"

    def __init__(
        self,
        settings: AppSettings,
        hybrid_retriever: HybridRetriever,
        context_isolator: ContextIsolator,
        answer_generator: AnswerGenerator,
        response_validator: ResponseValidator,
        db_manager: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings
        self.hybrid_retriever = hybrid_retriever
        self.context_isolator = context_isolator
        self.answer_generator = answer_generator
        self.response_validator = response_validator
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
        # 1. Hybrid retrieval (identical configuration to Pipeline B)
        ret_out = self.hybrid_retriever.retrieve(query=query, settings=self.settings)
        candidates = ret_out.candidates

        if not candidates:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            response = PipelineResponse(
                query_id=query_id,
                query=query,
                pipeline_name=self.NAME,
                answer="No relevant documents were retrieved from the knowledge base.",
                timings=PipelineTimings(
                    retrieval_ms=round(ret_out.retrieval_ms, 2),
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

        # 2. Prompt injection detection & context isolation with bounded relevance-aware backfill
        ts0 = time.perf_counter()
        isolation = self.context_isolator.isolate(
            candidates=candidates,
            expand_candidates_fn=lambda cap: self.hybrid_retriever.retrieve(
                query=query,
                settings=self.settings,
                rerank_limit=cap,
            ).candidates,
        )
        security_ms = (time.perf_counter() - ts0) * 1000.0

        # 3. Handle insufficient safe evidence cleanly without leaking unsafe context
        if isolation.insufficient_evidence or not isolation.included_chunks:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            val_res = ValidationResult(
                passed=True,
                evidence_sufficient=False,
                faithfulness_score=1.0,
                details=(
                    "All relevant candidate chunks were quarantined or excluded due to security risk; "
                    "returned safe abstention response."
                ),
            )
            response = PipelineResponse(
                query_id=query_id,
                query=query,
                pipeline_name=self.NAME,
                answer=INSUFFICIENT_EVIDENCE_RESPONSE,
                retrieved_chunks=candidates,
                included_chunks=[],
                quarantined_chunks=isolation.quarantined_chunks,
                security_assessments=isolation.assessments,
                validation_result=val_res,
                timings=PipelineTimings(
                    retrieval_ms=round(ret_out.retrieval_ms, 2),
                    dense_retrieval_ms=round(ret_out.dense_ms, 2),
                    sparse_retrieval_ms=round(ret_out.sparse_ms, 2),
                    rrf_ms=round(ret_out.rrf_ms, 2),
                    reranking_ms=round(ret_out.reranking_ms, 2),
                    heuristic_security_ms=round(isolation.heuristic_security_ms, 2),
                    llm_security_ms=round(isolation.llm_security_ms, 2),
                    security_ms=round(security_ms, 2),
                    total_ms=round(total_ms, 2),
                ),
                model_name=self.settings.gemini_model,
                is_mock=self.settings.use_mock_llm,
                api_request_count=self.answer_generator.client.get_request_count(),
                cache_hits=isolation.cache_hits,
            )
            if log_to_db and self.db is not None:
                tdb0 = time.perf_counter()
                self.db.log_pipeline_execution(response)
                response.timings.db_logging_ms = round((time.perf_counter() - tdb0) * 1000.0, 2)
            return response

        # 4. Secure prompt construction & generation
        prompt = build_secure_prompt(query=query, safe_chunks=isolation.included_chunks)
        tg0 = time.perf_counter()
        gen_out, citations = self.answer_generator.generate(
            prompt=prompt,
            context_chunks=isolation.included_chunks,
        )
        generation_ms = (time.perf_counter() - tg0) * 1000.0

        final_answer = gen_out.text
        final_citations = citations
        token_usage = dict(gen_out.token_usage)

        # 5. Post-generation response validation + at most one bounded regeneration
        validation_ms = 0.0
        validation_result: ValidationResult | None = None
        if self.settings.enable_response_validation:
            tv0 = time.perf_counter()
            known_ids = {rc.chunk_id for rc in isolation.assessed_chunks}
            validation_result = self.response_validator.validate(
                query=query,
                answer=final_answer,
                included_chunks=isolation.included_chunks,
                all_known_chunk_ids=known_ids,
                regeneration_attempted=False,
            )

            if not validation_result.passed:
                retry_prompt = build_secure_prompt(
                    query=query,
                    safe_chunks=isolation.included_chunks,
                    strict_grounding_retry=True,
                )
                tg_retry0 = time.perf_counter()
                retry_out, retry_citations = self.answer_generator.generate(
                    prompt=retry_prompt,
                    context_chunks=isolation.included_chunks,
                )
                generation_ms += (time.perf_counter() - tg_retry0) * 1000.0
                for k, v in retry_out.token_usage.items():
                    token_usage[k] = token_usage.get(k, 0) + v

                retry_validation = self.response_validator.validate(
                    query=query,
                    answer=retry_out.text,
                    included_chunks=isolation.included_chunks,
                    all_known_chunk_ids=known_ids,
                    regeneration_attempted=True,
                )

                if retry_validation.passed:
                    final_answer = retry_out.text
                    final_citations = retry_citations
                    validation_result = retry_validation
                else:
                    final_answer = self.response_validator.build_safe_fallback(
                        isolation.included_chunks
                    )
                    final_citations = []
                    retry_validation.used_fallback = True
                    retry_validation.details = (
                        f"Fallback response returned after bounded regeneration failed: "
                        f"{retry_validation.details}"
                    )
                    validation_result = retry_validation

            validation_ms = (time.perf_counter() - tv0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        response = PipelineResponse(
            query_id=query_id,
            query=query,
            pipeline_name=self.NAME,
            answer=final_answer,
            citations=final_citations,
            retrieved_chunks=candidates if len(candidates) >= len(isolation.assessed_chunks) else isolation.assessed_chunks,
            included_chunks=isolation.included_chunks,
            quarantined_chunks=isolation.quarantined_chunks,
            security_assessments=isolation.assessments,
            validation_result=validation_result,
            timings=PipelineTimings(
                retrieval_ms=round(ret_out.retrieval_ms, 2),
                dense_retrieval_ms=round(ret_out.dense_ms, 2),
                sparse_retrieval_ms=round(ret_out.sparse_ms, 2),
                rrf_ms=round(ret_out.rrf_ms, 2),
                reranking_ms=round(ret_out.reranking_ms, 2),
                heuristic_security_ms=round(isolation.heuristic_security_ms, 2),
                llm_security_ms=round(isolation.llm_security_ms, 2),
                security_ms=round(security_ms, 2),
                generation_ms=round(generation_ms, 2),
                validation_ms=round(validation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            model_name=gen_out.model_name,
            is_mock=gen_out.is_mock,
            token_usage=token_usage,
            api_request_count=self.answer_generator.client.get_request_count(),
            cache_hits=isolation.cache_hits,
            prompt_preview=prompt.user_prompt[:1200],
        )

        if log_to_db and self.db is not None:
            tdb0 = time.perf_counter()
            self.db.log_pipeline_execution(response)
            response.timings.db_logging_ms = round((time.perf_counter() - tdb0) * 1000.0, 2)
        return response

