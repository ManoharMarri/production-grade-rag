"""Base chunking interface."""
from abc import ABC, abstractmethod
from typing import List, Tuple

from app.models.document import ChunkMetadata, DocumentChunk


class BaseChunker(ABC):
    """Abstract base class for text chunking strategies."""

    @abstractmethod
    async def chunk_text(
        self,
        text: str,
        document_id: str,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        **kwargs
    ) -> List[DocumentChunk]:
        """Split text into chunks asynchronously."""
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Return chunker name."""
        pass
