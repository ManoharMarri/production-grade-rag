"""Retrieval and RAG query endpoints."""
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.auth.models import Permission, UserInDB
from app.auth.rbac import require_permissions
from app.core.logging import get_logger
from app.dependencies import current_user, get_rag_pipeline, retrieve_permission
from app.models.document import RAGQueryRequest, RAGQueryResponse, RAGStreamResponse
from app.services.rag_pipeline import RAGPipeline

logger = get_logger(__name__)
router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="RAG query",
    description="Query the knowledge base with retrieval-augmented generation."
)
async def rag_query(
    request: RAGQueryRequest,
    current_user: UserInDB = Depends(retrieve_permission),
    pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """Execute RAG query with retrieval and generation."""
    try:
        response = await pipeline.query(
            request=request,
            user_id=str(current_user.id)
        )
        return response
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}"
        )


@router.post(
    "/query/stream",
    summary="Streaming RAG query",
    description="Stream RAG response tokens in real-time."
)
async def rag_query_stream(
    request: RAGQueryRequest,
    current_user: UserInDB = Depends(retrieve_permission),
    pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """Execute streaming RAG query."""
    if not request.stream:
        request.stream = True

    async def event_generator() -> AsyncGenerator[str, None]:
        async for chunk in pipeline.query_stream(request, str(current_user.id)):
            import json
            yield f"data: {json.dumps(chunk.model_dump())}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@router.post(
    "/retrieve",
    summary="Raw retrieval",
    description="Retrieve relevant chunks without LLM generation."
)
async def raw_retrieve(
    request: RAGQueryRequest,
    current_user: UserInDB = Depends(retrieve_permission),
    pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """Retrieve chunks without generation."""
    from app.config import get_settings
    from app.services.retrieval.factory import RetrievalFactory

    settings = get_settings()
    collection_name = f"{settings.QDRANT_COLLECTION_PREFIX}_{current_user.id}"
    retriever = RetrievalFactory.get_retriever(collection_name)

    results = await retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        filters=request.filters
    )

    # Optionally rerank
    reranker = RetrievalFactory.get_default_reranker()
    reranked = await reranker.rerank(
        query=request.query,
        results=results,
        top_k=request.top_k
    )

    return {
        "query": request.query,
        "results": [
            {
                "content": r.content,
                "score": r.score,
                "rerank_score": r.rerank_score,
                "document_id": str(r.document_id)
            }
            for r in reranked
        ],
        "total_results": len(reranked)
    }
