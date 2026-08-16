"""API v1 router aggregation."""
from fastapi import APIRouter
from app.api.v1.endpoints import auth, documents, retrieval, admin

router = APIRouter(prefix="/api/v1")
router.include_router(auth.router)
router.include_router(documents.router)
router.include_router(retrieval.router)
router.include_router(admin.router)
