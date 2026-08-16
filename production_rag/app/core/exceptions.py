"""Custom exceptions for the RAG system."""

from fastapi import HTTPException, status


class RAGException(Exception):
    """Base exception for RAG system."""
    pass


class AuthenticationError(RAGException):
    """Authentication failure."""
    pass


class AuthorizationError(RAGException):
    """Authorization failure."""
    pass


class DocumentProcessingError(RAGException):
    """Document processing failure."""
    pass


class EmbeddingError(RAGException):
    """Embedding generation failure."""
    pass


class VectorStoreError(RAGException):
    """Vector store operation failure."""
    pass


class RetrievalError(RAGException):
    """Retrieval operation failure."""
    pass


class LLMError(RAGException):
    """LLM inference failure."""
    pass


# HTTP Exception factories
def credentials_exception() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def permission_exception() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Insufficient permissions",
    )


def not_found_exception(resource: str = "Resource") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"{resource} not found",
    )
