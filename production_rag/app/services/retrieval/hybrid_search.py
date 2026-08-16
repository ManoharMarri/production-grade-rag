"""Hybrid search retriever combining dense and sparse retrieval."""
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import get_settings
from app.core.logging import get_logger
from app.models.document import RetrievalResult
from app.services.embedding.base import BaseEmbedder
from app.services.retrieval.base import BaseRetriever
from app.services.vector_store.base import BaseVectorStore, SearchResult

logger = get_logger(__name__)
settings = get_settings()


class HybridRetriever(BaseRetriever):
    """Hybrid retriever with dense + keyword search and fusion."""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: BaseEmbedder,
        collection_name: str,
        alpha: float = 0.7
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.collection_name = collection_name
        self.alpha = alpha  # Weight for dense vs sparse

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """Retrieve with hybrid scoring."""
        # Dense retrieval
        query_embedding = await self.embedder.embed(query)
        dense_results = await self.vector_store.search(
            self.collection_name,
            query_embedding,
            top_k=top_k * 2,  # Over-fetch for fusion
            filters=filters
        )

        # Sparse/keyword retrieval (simple implementation)
        sparse_results = await self._sparse_retrieve(query, top_k * 2, filters)

        # Fuse results
        fused = self._fuse_results(dense_results, sparse_results, top_k)

        logger.info(
            "Hybrid retrieval completed",
            query=query[:50],
            results=len(fused),
            dense=len(dense_results),
            sparse=len(sparse_results)
        )

        return fused

    async def _sparse_retrieve(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """Simple keyword-based retrieval."""
        # In production, use BM25 or Elasticsearch
        # This is a simplified implementation
        query_terms = set(query.lower().split())

        # Get all results (in production, use proper sparse index)
        # For demo, return empty - real implementation would use sparse vector store
        return []

    def _fuse_results(
        self,
        dense: List[SearchResult],
        sparse: List[SearchResult],
        top_k: int
    ) -> List[RetrievalResult]:
        """Fuse dense and sparse results with RRF."""
        # Reciprocal Rank Fusion
        scores: Dict[str, float] = {}
        results_map: Dict[str, SearchResult] = {}

        # Dense scores
        for rank, result in enumerate(dense):
            key = str(result.chunk.id)
            scores[key] = scores.get(key, 0) + self.alpha * (1.0 / (rank + 1))
            results_map[key] = result

        # Sparse scores
        for rank, result in enumerate(sparse):
            key = str(result.chunk.id)
            scores[key] = scores.get(key, 0) + (1 - self.alpha) * (1.0 / (rank + 1))
            results_map[key] = result

        # Sort by fused score
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        retrieval_results = []
        for key, score in sorted_items[:top_k]:
            result = results_map[key]
            retrieval_results.append(RetrievalResult(
                chunk_id=result.chunk.id,
                document_id=result.chunk.document_id,
                content=result.chunk.content,
                score=score,
                metadata=result.metadata
            ))

        return retrieval_results
