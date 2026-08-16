"""Document management endpoints with RBAC."""
import asyncio
from typing import List
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status

from app.auth.models import Permission, UserInDB
from app.auth.rbac import require_permissions
from app.config import get_settings
from app.core.exceptions import DocumentProcessingError
from app.core.logging import get_logger
from app.dependencies import current_user, get_rag_pipeline, upload_permission
from app.models.document import (
    Document,
    DocumentStatus,
    DocumentUploadResponse,
    DocumentStatusResponse,
)
from app.services.document_processor import document_processor
from app.services.rag_pipeline import RAGPipeline

logger = get_logger(__name__)
settings = get_settings()
router = APIRouter(prefix="/documents", tags=["Documents"])

# In-memory document store (replace with DB)
_documents_db: dict[str, Document] = {}


async def _process_doc_background(
    file_content: bytes,
    document: Document,
    pipeline: RAGPipeline
):
    """Background task for document processing."""
    try:
        # Extract text
        _, text = await document_processor.process_document(
            file_content=file_content,
            filename=document.filename,
            mime_type=document.mime_type,
            owner_id=document.owner_id
        )

        # Run through RAG pipeline
        await pipeline.process_document(text, document)

    except Exception as e:
        document.status = DocumentStatus.FAILED
        document.error_message = str(e)
        logger.error(f"Background processing failed: {e}")


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and process document",
    description="Upload a document for async preprocessing, chunking, and embedding."
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Document file to upload"),
    chunk_strategy: str = Form(default="recursive"),
    current_user: UserInDB = Depends(upload_permission),
    pipeline: RAGPipeline = Depends(get_rag_pipeline)
):
    """Upload document with async processing."""
    # Validate file
    if file.size and file.size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max size: {settings.MAX_FILE_SIZE_MB}MB"
        )

    if file.content_type not in settings.SUPPORTED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported type: {file.content_type}"
        )

    # Read file content
    content = await file.read()

    # Create document record
    document = Document(
        filename=file.filename,
        original_name=file.filename,
        mime_type=file.content_type or "application/octet-stream",
        size_bytes=len(content),
        status=DocumentStatus.PENDING,
        owner_id=current_user.id
    )

    _documents_db[str(document.id)] = document

    # Start background processing
    background_tasks.add_task(
        _process_doc_background,
        content,
        document,
        pipeline
    )

    logger.info(
        "Document upload accepted",
        document_id=str(document.id),
        user_id=str(current_user.id),
        filename=file.filename
    )

    return DocumentUploadResponse(
        document_id=document.id,
        filename=file.filename,
        status=DocumentStatus.PENDING,
        message="Document accepted for processing"
    )


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get document processing status"
)
async def get_document_status(
    document_id: UUID,
    current_user: UserInDB = Depends(current_user)
):
    """Get document processing status."""
    doc = _documents_db.get(str(document_id))
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Check ownership or admin
    if doc.owner_id != current_user.id and current_user.role.value != "admin":
        raise HTTPException(status_code=403, detail="Not authorized")

    # Calculate progress
    progress = 0.0
    if doc.status == DocumentStatus.INDEXED:
        progress = 1.0
    elif doc.status == DocumentStatus.EMBEDDING:
        progress = 0.8
    elif doc.status == DocumentStatus.CHUNKING:
        progress = 0.5
    elif doc.status == DocumentStatus.PROCESSING:
        progress = 0.2

    return DocumentStatusResponse(
        document_id=doc.id,
        status=doc.status,
        progress=progress,
        chunks_count=doc.chunks_count,
        error_message=doc.error_message
    )


@router.get(
    "/",
    summary="List user documents"
)
async def list_documents(
    current_user: UserInDB = Depends(current_user),
    skip: int = 0,
    limit: int = 20
):
    """List documents for current user."""
    user_docs = [
        doc for doc in _documents_db.values()
        if doc.owner_id == current_user.id
    ]
    return {
        "items": user_docs[skip:skip + limit],
        "total": len(user_docs)
    }


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete document"
)
async def delete_document(
    document_id: UUID,
    current_user: UserInDB = Depends(require_permissions([Permission.DOCUMENT_DELETE]))
):
    """Delete document and its chunks."""
    doc = _documents_db.get(str(document_id))
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if doc.owner_id != current_user.id and current_user.role.value != "admin":
        raise HTTPException(status_code=403, detail="Not authorized")

    # Delete from vector store
    from app.services.vector_store.factory import VectorStoreFactory
    store = VectorStoreFactory.get_default_store()
    collection = f"{settings.QDRANT_COLLECTION_PREFIX}_{doc.owner_id}"
    await store.delete_document_chunks(collection, document_id)

    del _documents_db[str(document_id)]

    logger.info("Document deleted", document_id=str(document_id))
    return None
