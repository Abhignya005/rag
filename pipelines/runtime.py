"""Shared runtime service container wiring all RAGShield components together."""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import AppSettings
from core.embeddings import EmbeddingProvider, SentenceTransformerEmbeddings
from core.ingestion_service import IngestionService
from core.vector_store import FaissVectorStore
from database.db_manager import DatabaseManager
from generation.answer_generator import AnswerGenerator
from generation.gemini_client import GeminiClient
from pipelines.advanced_rag import AdvancedRAGPipeline
from pipelines.naive_rag import NaiveRAGPipeline
from pipelines.secure_rag import SecureRAGPipeline
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker, RerankerProtocol
from retrieval.sparse_retriever import SparseRetriever
from security.assessment_cache import SecurityAssessmentCache
from security.context_isolation import ContextIsolator
from security.injection_detector import PromptInjectionDetector
from security.llm_detector import LLMDetector
from security.response_validator import ResponseValidator
from security.rule_engine import RuleEngine


@dataclass
class RAGShieldRuntime:
    """Assembled application runtime holding synchronized stores, retrievers, and pipelines."""

    settings: AppSettings
    db: DatabaseManager
    vector_store: FaissVectorStore
    sparse_retriever: SparseRetriever
    ingestion: IngestionService
    gemini_client: GeminiClient
    detector: PromptInjectionDetector
    naive_pipeline: NaiveRAGPipeline
    advanced_pipeline: AdvancedRAGPipeline
    secure_pipeline: SecureRAGPipeline

    def get_pipeline(self, name: str):
        mapping = {
            "Naive RAG": self.naive_pipeline,
            "Advanced RAG": self.advanced_pipeline,
            "RAGShield": self.secure_pipeline,
        }
        if name not in mapping:
            raise ValueError(f"Unknown pipeline '{name}'. Expected one of: {list(mapping)}")
        return mapping[name]


def build_runtime(
    settings: AppSettings,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: RerankerProtocol | None = None,
) -> RAGShieldRuntime:
    """Construct and synchronize the full RAGShield runtime from AppSettings."""
    db = DatabaseManager(settings.database_path)
    embeddings = embedding_provider or SentenceTransformerEmbeddings(settings.embedding_model)
    vector_store = FaissVectorStore(settings.faiss_index_dir, embedding_provider=embeddings)
    loaded = vector_store.load()

    all_chunks = db.get_all_chunks()
    sparse_retriever = SparseRetriever(all_chunks)

    # Keep FAISS synchronized with SQLite chunks on startup
    if all_chunks and (not loaded or vector_store.total_vectors != len(all_chunks)):
        vector_store.rebuild(all_chunks)

    ingestion = IngestionService(
        settings=settings,
        db_manager=db,
        vector_store=vector_store,
        sparse_retriever=sparse_retriever,
    )

    dense_retriever = DenseRetriever(vector_store=vector_store)
    resolved_reranker = reranker or CrossEncoderReranker(settings.reranker_model)
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        reranker=resolved_reranker,
    )

    gemini_client = GeminiClient(settings)
    answer_generator = AnswerGenerator(gemini_client)
    rule_engine = RuleEngine()
    llm_detector = LLMDetector(gemini_client)
    sec_cache = SecurityAssessmentCache(db_manager=db)
    detector = PromptInjectionDetector(
        settings=settings,
        rule_engine=rule_engine,
        llm_detector=llm_detector,
        cache=sec_cache,
    )
    isolator = ContextIsolator(detector=detector, settings=settings)
    validator = ResponseValidator(settings=settings, gemini_client=gemini_client)

    naive_pipeline = NaiveRAGPipeline(
        settings=settings,
        dense_retriever=dense_retriever,
        answer_generator=answer_generator,
        db_manager=db,
    )
    advanced_pipeline = AdvancedRAGPipeline(
        settings=settings,
        hybrid_retriever=hybrid_retriever,
        answer_generator=answer_generator,
        db_manager=db,
    )
    secure_pipeline = SecureRAGPipeline(
        settings=settings,
        hybrid_retriever=hybrid_retriever,
        context_isolator=isolator,
        answer_generator=answer_generator,
        response_validator=validator,
        db_manager=db,
    )

    return RAGShieldRuntime(
        settings=settings,
        db=db,
        vector_store=vector_store,
        sparse_retriever=sparse_retriever,
        ingestion=ingestion,
        gemini_client=gemini_client,
        detector=detector,
        naive_pipeline=naive_pipeline,
        advanced_pipeline=advanced_pipeline,
        secure_pipeline=secure_pipeline,
    )

