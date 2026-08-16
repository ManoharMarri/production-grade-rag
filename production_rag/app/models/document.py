"""Document and chunk models."""
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    """Document processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentType(str, Enum):
    """Supported document types."""
    PDF = "pdf"
    TXT = "txt"
    MD = "md"
    DOCX = "docx"
    HTML = "html"


class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""
    chunk_index: int
    start_char: int
    end_char: int
    page_number: Optional[int] = None
    section_header: Optional[str] = None
    token_count: Optional[int] = None
    word_count: Optional[int] = None


class DocumentChunk(BaseModel):
    """A chunk of a document with embedding."""
    id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    content: str
    embedding: Optional[List[float]] = None
    metadata: ChunkMetadata
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Document(BaseModel):
    """Document model."""
    id: UUID = Field(default_factory=uuid4)
    filename: str
    original_name: str
    mime_type: str
    size_bytes: int
    status: DocumentStatus = DocumentStatus.PENDING
    owner_id: UUID
    metadata: Dict[str, Any] = Field(default_factory=dict)
    chunks_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    error_message: Optional[str] = None

    class Config:
        from_attributes = True


class DocumentUploadResponse(BaseModel):
    """Response for document upload."""
    document_id: UUID
    filename: str
    status: DocumentStatus
    message: str


class DocumentStatusResponse(BaseModel):
    """Response for document status."""
    document_id: UUID
    status: DocumentStatus
    progress: float = Field(0.0, ge=0.0, le=1.0)
    chunks_count: int = 0
    error_message: Optional[str] = None


class RetrievalResult(BaseModel):
    """Single retrieval result."""
    chunk_id: UUID
    document_id: UUID
    content: str
    score: float
    metadata: Dict[str, Any]
    rerank_score: Optional[float] = None


class RAGQueryRequest(BaseModel):
    """RAG query request."""
    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(5, ge=1, le=20)
    filters: Optional[Dict[str, Any]] = None
    include_sources: bool = True
    stream: bool = False
    temperature: Optional[float] = Field(0.1, ge=0.0, le=2.0)


class RAGQueryResponse(BaseModel):
    """RAG query response."""
    answer: str
    sources: List[RetrievalResult]
    query_time_ms: float
    total_tokens: Optional[int] = None
    model: str


class RAGStreamResponse(BaseModel):
    """RAG streaming response chunk."""
    delta: str
    finish_reason: Optional[str] = None
    sources: Optional[List[RetrievalResult]] = None
