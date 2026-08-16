"""OpenAI embedding service with async support."""
import asyncio
from typing import List

import httpx
from app.config import get_settings
from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger
from app.services.embedding.base import BaseEmbedder

logger = get_logger(__name__)
settings = get_settings()


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI async embedder with batching and caching."""

    def __init__(self):
        self.api_key = settings.OPENAI_API_KEY
        self.model = settings.OPENAI_EMBEDDING_MODEL
        self.dimension = settings.VECTOR_DIMENSION
        self.base_url = "https://api.openai.com/v1"
        self._cache: dict[str, List[float]] = {}
        self._semaphore = asyncio.Semaphore(10)  # Rate limiting

    def get_dimension(self) -> int:
        return self.dimension

    def get_model_name(self) -> str:
        return self.model

    async def embed(self, text: str) -> List[float]:
        """Embed single text with caching."""
        cache_key = f"{self.model}:{hash(text)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        results = await self.embed_batch([text])
        embedding = results[0]
        self._cache[cache_key] = embedding
        return embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed batch of texts with concurrency control."""
        if not texts:
            return []

        # Check cache first
        uncached_texts = []
        uncached_indices = []
        results = [None] * len(texts)

        for i, text in enumerate(texts):
            cache_key = f"{self.model}:{hash(text)}"
            if cache_key in self._cache:
                results[i] = self._cache[cache_key]
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)

        if not uncached_texts:
            return results

        # Process uncached texts with semaphore
        async with self._semaphore:
            try:
                embeddings = await self._call_api(uncached_texts)

                # Store in cache and results
                for idx, emb in zip(uncached_indices, embeddings):
                    results[idx] = emb
                    cache_key = f"{self.model}:{hash(texts[idx])}"
                    self._cache[cache_key] = emb

                return results

            except Exception as e:
                logger.error("Embedding API error", error=str(e))
                raise EmbeddingError(f"Failed to generate embeddings: {e}")

    async def _call_api(self, texts: List[str]) -> List[List[float]]:
        """Call OpenAI embedding API."""
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "input": texts,
                    "model": self.model,
                    "encoding_format": "float"
                }
            )
            response.raise_for_status()
            data = response.json()

            # Sort by index to maintain order
            embeddings = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in embeddings]

    def clear_cache(self):
        """Clear embedding cache."""
        self._cache.clear()


class SentenceTransformerEmbedder(BaseEmbedder):
    """Local sentence-transformer embedder with async wrapper."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self.dimension = 384  # Default for all-MiniLM-L6-v2

    def _load_model(self):
        """Lazy load the model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self.dimension = self._model.get_sentence_embedding_dimension()
            except ImportError:
                raise EmbeddingError("sentence-transformers not installed")
        return self._model

    def get_dimension(self) -> int:
        return self.dimension

    def get_model_name(self) -> str:
        return self.model_name

    async def embed(self, text: str) -> List[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Run embedding in thread pool."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._embed_sync, texts)

    def _embed_sync(self, texts: List[str]) -> List[List[float]]:
        model = self._load_model()
        embeddings = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
