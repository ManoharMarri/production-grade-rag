"""Reranking service for retrieved results."""
import asyncio
from typing import List, Optional

import httpx
from app.config import get_settings
from app.core.exceptions import RetrievalError
from app.core.logging import get_logger
from app.models.document import RetrievalResult

logger = get_logger(__name__)
settings = get_settings()


class BaseReranker:
    """Base reranker interface."""

    async def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """Rerank results and return top_k."""
        raise NotImplementedError


class CohereReranker(BaseReranker):
    """Cohere reranker API."""

    def __init__(self):
        self.api_key = settings.COHERE_API_KEY
        self.model = "rerank-english-v3.0"
        self.base_url = "https://api.cohere.com/v1"
        self._semaphore = asyncio.Semaphore(5)

    async def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """Rerank using Cohere API."""
        if not results or not self.api_key:
            return results[:top_k]

        async with self._semaphore:
            try:
                documents = [r.content for r in results]

                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        f"{self.base_url}/rerank",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "query": query,
                            "documents": documents,
                            "model": self.model,
                            "top_n": top_k,
                            "return_documents": False
                        }
                    )
                    response.raise_for_status()
                    data = response.json()

                # Reorder results based on rerank scores
                reranked = []
                for item in data.get("results", []):
                    idx = item["index"]
                    if idx < len(results):
                        result = results[idx]
                        result.rerank_score = item["relevance_score"]
                        reranked.append(result)

                logger.info(
                    "Reranking completed",
                    query=query[:50],
                    input_count=len(results),
                    output_count=len(reranked)
                )

                return reranked

            except Exception as e:
                logger.error(f"Reranking failed: {e}")
                # Fallback to original ordering
                return results[:top_k]


class CrossEncoderReranker(BaseReranker):
    """Local cross-encoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """Lazy load cross-encoder."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            except ImportError:
                raise RetrievalError("sentence-transformers not installed")
        return self._model

    async def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """Rerank using local cross-encoder."""
        if not results:
            return []

        loop = asyncio.get_event_loop()

        def _rerank():
            model = self._load_model()
            pairs = [(query, r.content) for r in results]
            scores = model.predict(pairs)

            # Attach scores and sort
            for result, score in zip(results, scores):
                result.rerank_score = float(score)

            sorted_results = sorted(
                results,
                key=lambda x: x.rerank_score or 0,
                reverse=True
            )
            return sorted_results[:top_k]

        return await loop.run_in_executor(None, _rerank)


class NoOpReranker(BaseReranker):
    """No-op reranker that just truncates to top_k."""

    async def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 5
    ) -> List[RetrievalResult]:
        return results[:top_k]
