"""End-to-end RAG pipeline orchestrator."""
import time
from typing import AsyncGenerator, List, Optional

from app.config import get_settings
from app.core.exceptions import RAGException
from app.core.logging import get_logger
from app.models.document import (
    Document,
    DocumentChunk,
    DocumentStatus,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGStreamResponse,
    RetrievalResult,
)
from app.services.chunking.factory import ChunkerFactory
from app.services.embedding.factory import EmbedderFactory
from app.services.llm.factory import LLMFactory
from app.services.llm.prompt_templates import PromptTemplates
from app.services.retrieval.factory import RetrievalFactory
from app.services.vector_store.factory import VectorStoreFactory

logger = get_logger(__name__)
settings = get_settings()


class RAGPipeline:
    """Production RAG pipeline with full async support."""

    def __init__(self):
        self.embedder = EmbedderFactory.get_default_embedder()
        self.vector_store = VectorStoreFactory.get_default_store()
        self.llm = LLMFactory.get_default_llm()
        self.chunker = ChunkerFactory.get_chunker()

    async def process_document(
        self,
        text: str,
        document: Document
    ) -> List[DocumentChunk]:
        """Process document: chunk, embed, index."""
        try:
            # 1. Chunking
            document.status = DocumentStatus.CHUNKING
            chunks = await self.chunker.chunk_text(
                text=text,
                document_id=str(document.id),
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP
            )
            logger.info(
                "Document chunked",
                document_id=str(document.id),
                chunks=len(chunks)
            )

            # 2. Embedding
            document.status = DocumentStatus.EMBEDDING
            texts = [chunk.content for chunk in chunks]
            embeddings = await self.embedder.embed_batch(texts)

            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding = embedding

            logger.info(
                "Embeddings generated",
                document_id=str(document.id),
                embeddings=len(embeddings)
            )

            # 3. Indexing
            collection_name = self._get_collection_name(document.owner_id)
            await self.vector_store.create_collection(
                collection_name,
                self.embedder.get_dimension()
            )
            await self.vector_store.upsert_chunks(collection_name, chunks)

            document.status = DocumentStatus.INDEXED
            document.chunks_count = len(chunks)

            logger.info(
                "Document indexed",
                document_id=str(document.id),
                collection=collection_name
            )

            return chunks

        except Exception as e:
            document.status = DocumentStatus.FAILED
            document.error_message = str(e)
            logger.error(
                "Document processing failed",
                document_id=str(document.id),
                error=str(e)
            )
            raise RAGException(f"Pipeline failed: {e}")

    async def query(
        self,
        request: RAGQueryRequest,
        user_id: str
    ) -> RAGQueryResponse:
        """Execute RAG query."""
        start_time = time.time()

        try:
            # 1. Retrieve
            collection_name = self._get_collection_name(user_id)
            retriever = RetrievalFactory.get_retriever(collection_name)

            results = await retriever.retrieve(
                query=request.query,
                top_k=settings.TOP_K_RETRIEVE,
                filters=request.filters
            )

            # 2. Rerank
            reranker = RetrievalFactory.get_default_reranker()
            reranked = await reranker.rerank(
                query=request.query,
                results=results,
                top_k=settings.TOP_K_RERANK
            )

            # 3. Generate prompt
            prompt = PromptTemplates.build_rag_prompt(
                question=request.query,
                results=reranked,
                include_citations=request.include_sources
            )

            # 4. Generate answer
            answer = await self.llm.generate(
                prompt=prompt,
                system_prompt=PromptTemplates.SYSTEM_PROMPT,
                temperature=request.temperature
            )

            query_time = (time.time() - start_time) * 1000

            logger.info(
                "RAG query completed",
                query=request.query[:50],
                results=len(reranked),
                time_ms=query_time
            )

            return RAGQueryResponse(
                answer=answer,
                sources=reranked,
                query_time_ms=query_time,
                model=self.llm.get_model_name()
            )

        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            raise RAGException(f"Query failed: {e}")

    async def query_stream(
        self,
        request: RAGQueryRequest,
        user_id: str
    ) -> AsyncGenerator[RAGStreamResponse, None]:
        """Execute streaming RAG query."""
        try:
            # Retrieve and rerank
            collection_name = self._get_collection_name(user_id)
            retriever = RetrievalFactory.get_retriever(collection_name)

            results = await retriever.retrieve(
                query=request.query,
                top_k=settings.TOP_K_RETRIEVE
            )

            reranker = RetrievalFactory.get_default_reranker()
            reranked = await reranker.rerank(
                query=request.query,
                results=results,
                top_k=settings.TOP_K_RERANK
            )

            # Build prompt
            prompt = PromptTemplates.build_rag_prompt(
                question=request.query,
                results=reranked
            )

            # Stream response
            async for token in self.llm.generate_stream(
                prompt=prompt,
                system_prompt=PromptTemplates.SYSTEM_PROMPT,
                temperature=request.temperature
            ):
                yield RAGStreamResponse(delta=token)

            # Send sources at the end
            yield RAGStreamResponse(
                delta="",
                finish_reason="stop",
                sources=reranked
            )

        except Exception as e:
            logger.error(f"Streaming query failed: {e}")
            yield RAGStreamResponse(
                delta=f"\n[Error: {str(e)}]",
                finish_reason="error"
            )

    def _get_collection_name(self, user_id: str) -> str:
        """Generate collection name for user."""
        return f"{settings.QDRANT_COLLECTION_PREFIX}_{user_id}"


# Singleton
rag_pipeline = RAGPipeline()
