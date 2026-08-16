"""Shared dependencies."""
from fastapi import Depends

from app.auth.rbac import get_current_active_user, PermissionChecker
from app.auth.models import Permission, UserInDB
from app.services.rag_pipeline import RAGPipeline, rag_pipeline


current_user = get_current_active_user

upload_permission = PermissionChecker([Permission.DOCUMENT_UPLOAD])
delete_permission = PermissionChecker([Permission.DOCUMENT_DELETE])
retrieve_permission = PermissionChecker([Permission.RETRIEVE])
admin_permission = PermissionChecker([Permission.USER_MANAGE])


def get_rag_pipeline() -> RAGPipeline:
    """Dependency to get RAG pipeline instance."""
    return rag_pipeline
