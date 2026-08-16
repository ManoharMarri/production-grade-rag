"""Chunker factory for strategy pattern."""
from typing import Optional

from app.config import get_settings
from app.core.logging import get_logger
from app.services.chunking.base import BaseChunker
from app.services.chunking.recursive import RecursiveCharacterChunker
from app.services.chunking.semantic import SemanticChunker

logger = get_logger(__name__)
settings = get_settings()


class ChunkerFactory:
    """Factory for creating chunking strategies."""

    _chunkers: dict[str, BaseChunker] = {}

    @classmethod
    def get_chunker(cls, strategy: Optional[str] = None) -> BaseChunker:
        """Get or create chunker by strategy name."""
        strategy = strategy or settings.CHUNK_STRATEGY

        if strategy not in cls._chunkers:
            if strategy == "recursive":
                cls._chunkers[strategy] = RecursiveCharacterChunker()
            elif strategy == "semantic":
                from app.services.embedding.factory import EmbedderFactory
                embedder = EmbedderFactory.get_embedder()
                cls._chunkers[strategy] = SemanticChunker(embedder)
            else:
                logger.warning(f"Unknown chunking strategy: {strategy}, using recursive")
                cls._chunkers[strategy] = RecursiveCharacterChunker()

        return cls._chunkers[strategy]

    @classmethod
    def register_chunker(cls, name: str, chunker: BaseChunker) -> None:
        """Register a custom chunker."""
        cls._chunkers[name] = chunker
        logger.info(f"Registered custom chunker: {name}")
