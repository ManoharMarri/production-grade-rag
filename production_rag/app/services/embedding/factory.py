"""Embedder factory."""
from app.config import get_settings
from app.core.logging import get_logger
from app.services.embedding.base import BaseEmbedder
from app.services.embedding.openai_embedder import OpenAIEmbedder, SentenceTransformerEmbedder

logger = get_logger(__name__)
settings = get_settings()


class EmbedderFactory:
    """Factory for creating embedding services."""

    _embedders: dict[str, BaseEmbedder] = {}

    @classmethod
    def get_embedder(cls, provider: str = "openai") -> BaseEmbedder:
        """Get or create embedder by provider."""
        if provider not in cls._embedders:
            if provider == "openai":
                cls._embedders[provider] = OpenAIEmbedder()
            elif provider == "sentence-transformers":
                cls._embedders[provider] = SentenceTransformerEmbedder()
            else:
                raise ValueError(f"Unknown embedder provider: {provider}")

            logger.info(f"Initialized embedder: {provider}")

        return cls._embedders[provider]

    @classmethod
    def get_default_embedder(cls) -> BaseEmbedder:
        """Get default embedder based on configuration."""
        if settings.OPENAI_API_KEY:
            return cls.get_embedder("openai")
        return cls.get_embedder("sentence-transformers")
