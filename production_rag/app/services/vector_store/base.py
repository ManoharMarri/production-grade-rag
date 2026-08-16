"""Base vector store interface."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from uuid import UUID

from app.models.document import DocumentChunk


class SearchResult:
    """Vector search result."""
    def __init__(self, chunk: DocumentChunk, score: float, metadata: Dict[str, Any]):
        self.chunk = chunk
        self.score = score
        self.metadata = metadata


class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    async def create_collection(self, name: str, dimension: int) -> None:
        """Create a new collection."""
        pass

    @abstractmethod
    async def delete_collection(self, name: str) -> None:
        """Delete a collection."""
        pass

    @abstractmethod
    async def upsert_chunks(
        self,
        collection_name: str,
        chunks: List[DocumentChunk]
    ) -> None:
        """Insert or update chunks."""
        pass

    @abstractmethod
    async def search(
        self,
        collection_name: str,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search for similar chunks."""
        pass

    @abstractmethod
    async def delete_document_chunks(
        self,
        collection_name: str,
        document_id: UUID
    ) -> None:
        """Delete all chunks for a document."""
        pass

    @abstractmethod
    async def collection_exists(self, name: str) -> bool:
        """Check if collection exists."""
        pass
