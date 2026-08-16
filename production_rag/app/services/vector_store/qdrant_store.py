"""Qdrant vector store implementation with async support."""
from typing import Any, Dict, List, Optional
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import get_settings
from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger
from app.models.document import DocumentChunk
from app.services.vector_store.base import BaseVectorStore, SearchResult

logger = get_logger(__name__)
settings = get_settings()


class QdrantVectorStore(BaseVectorStore):
    """Async Qdrant vector store."""

    def __init__(self):
        self.client = AsyncQdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
        )
        self._collections_cache: set = set()

    async def create_collection(self, name: str, dimension: int) -> None:
        """Create collection if not exists."""
        try:
            exists = await self.collection_exists(name)
            if exists:
                logger.info(f"Collection {name} already exists")
                return

            await self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(
                    size=dimension,
                    distance=Distance.COSINE
                )
            )
            self._collections_cache.add(name)
            logger.info(f"Created collection: {name}")

        except Exception as e:
            logger.error(f"Failed to create collection: {e}")
            raise VectorStoreError(f"Collection creation failed: {e}")

    async def delete_collection(self, name: str) -> None:
        """Delete collection."""
        try:
            await self.client.delete_collection(collection_name=name)
            self._collections_cache.discard(name)
            logger.info(f"Deleted collection: {name}")
        except Exception as e:
            raise VectorStoreError(f"Collection deletion failed: {e}")

    async def upsert_chunks(
        self,
        collection_name: str,
        chunks: List[DocumentChunk]
    ) -> None:
        """Upsert chunks into Qdrant."""
        if not chunks:
            return

        try:
            points = []
            for chunk in chunks:
                if chunk.embedding is None:
                    continue

                points.append(PointStruct(
                    id=str(chunk.id),
                    vector=chunk.embedding,
                    payload={
                        "document_id": str(chunk.document_id),
                        "content": chunk.content,
                        "metadata": chunk.metadata.model_dump(),
                        "created_at": chunk.created_at.isoformat()
                    }
                ))

            if points:
                await self.client.upsert(
                    collection_name=collection_name,
                    points=points
                )
                logger.info(
                    f"Upserted {len(points)} chunks to {collection_name}"
                )

        except Exception as e:
            logger.error(f"Upsert failed: {e}")
            raise VectorStoreError(f"Chunk upsert failed: {e}")

    async def search(
        self,
        collection_name: str,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search Qdrant with optional filters."""
        try:
            qdrant_filter = self._build_filter(filters) if filters else None

            results = await self.client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=top_k,
                query_filter=qdrant_filter,
                with_payload=True
            )

            search_results = []
            for scored_point in results:
                payload = scored_point.payload
                chunk = DocumentChunk(
                    id=scored_point.id,
                    document_id=payload.get("document_id"),
                    content=payload.get("content", ""),
                    metadata=payload.get("metadata", {})
                )
                search_results.append(SearchResult(
                    chunk=chunk,
                    score=scored_point.score,
                    metadata=payload
                ))

            return search_results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise VectorStoreError(f"Vector search failed: {e}")

    async def delete_document_chunks(
        self,
        collection_name: str,
        document_id: UUID
    ) -> None:
        """Delete all chunks for a document."""
        try:
            await self.client.delete(
                collection_name=collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=str(document_id))
                        )
                    ]
                )
            )
            logger.info(f"Deleted chunks for document {document_id}")
        except Exception as e:
            raise VectorStoreError(f"Chunk deletion failed: {e}")

    async def collection_exists(self, name: str) -> bool:
        """Check if collection exists."""
        if name in self._collections_cache:
            return True

        try:
            collections = await self.client.get_collections()
            exists = name in [c.name for c in collections.collections]
            if exists:
                self._collections_cache.add(name)
            return exists
        except Exception:
            return False

    def _build_filter(self, filters: Dict[str, Any]) -> Filter:
        """Build Qdrant filter from dict."""
        conditions = []
        for key, value in filters.items():
            conditions.append(
                FieldCondition(
                    key=key,
                    match=MatchValue(value=value)
                )
            )
        return Filter(must=conditions)
