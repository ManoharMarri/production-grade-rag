"""Retrieval factory."""
from app.config import get_settings
from app.core.logging import get_logger
from app.services.embedding.factory import EmbedderFactory
from app.services.retrieval.base import BaseRetriever
from app.services.retrieval.hybrid_search import HybridRetriever
from app.services.retrieval.reranker import (
    BaseReranker,
    CohereReranker,
    CrossEncoderReranker,
    NoOpReranker,
)
from app.services.vector_store.factory import VectorStoreFactory

logger = get_logger(__name__)
settings = get_settings()


class RetrievalFactory:
    """Factory for retrieval components."""

    _retrievers: dict[str, BaseRetriever] = {}
    _rerankers: dict[str, BaseReranker] = {}

    @classmethod
    def get_retriever(
        cls,
        collection_name: str,
        strategy: str = "hybrid"
    ) -> BaseRetriever:
        """Get or create retriever."""
        key = f"{collection_name}:{strategy}"
        if key not in cls._retrievers:
            vector_store = VectorStoreFactory.get_default_store()
            embedder = EmbedderFactory.get_default_embedder()

            if strategy == "hybrid":
                cls._retrievers[key] = HybridRetriever(
                    vector_store=vector_store,
                    embedder=embedder,
                    collection_name=collection_name,
                    alpha=settings.HYBRID_SEARCH_ALPHA
                )
            else:
                raise ValueError(f"Unknown retrieval strategy: {strategy}")

            logger.info(f"Initialized retriever: {key}")

        return cls._retrievers[key]

    @classmethod
    def get_reranker(cls, provider: str = "auto") -> BaseReranker:
        """Get or create reranker."""
        if provider not in cls._rerankers:
            if provider == "cohere" and settings.COHERE_API_KEY:
                cls._rerankers[provider] = CohereReranker()
            elif provider == "cross-encoder":
                cls._rerankers[provider] = CrossEncoderReranker()
            else:
                cls._rerankers[provider] = NoOpReranker()

            logger.info(f"Initialized reranker: {provider}")

        return cls._rerankers[provider]

    @classmethod
    def get_default_reranker(cls) -> BaseReranker:
        """Get default reranker based on config."""
        if settings.RERANKER_MODEL == "cohere" and settings.COHERE_API_KEY:
            return cls.get_reranker("cohere")
        elif settings.RERANKER_MODEL == "cross-encoder":
            return cls.get_reranker("cross-encoder")
        return cls.get_reranker("noop")
