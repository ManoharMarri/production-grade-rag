"""Vector store factory."""
from app.config import get_settings
from app.core.logging import get_logger
from app.services.vector_store.base import BaseVectorStore
from app.services.vector_store.qdrant_store import QdrantVectorStore

logger = get_logger(__name__)
settings = get_settings()


class VectorStoreFactory:
    """Factory for vector store implementations."""

    _stores: dict[str, BaseVectorStore] = {}

    @classmethod
    def get_store(cls, provider: str = "qdrant") -> BaseVectorStore:
        """Get or create vector store."""
        if provider not in cls._stores:
            if provider == "qdrant":
                cls._stores[provider] = QdrantVectorStore()
            else:
                raise ValueError(f"Unknown vector store provider: {provider}")

            logger.info(f"Initialized vector store: {provider}")

        return cls._stores[provider]

    @classmethod
    def get_default_store(cls) -> BaseVectorStore:
        """Get default vector store."""
        return cls.get_store("qdrant")
