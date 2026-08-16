"""Application entry point with lifespan management."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import router
from app.auth.models import Role, UserInDB
from app.auth.rbac import create_demo_user
from app.config import get_settings
from app.core.logging import configure_logging
from app.core.security import get_password_hash

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    configure_logging(settings.LOG_LEVEL)

    # Seed demo admin user
    demo_admin = UserInDB(
        email="admin@example.com",
        full_name="Admin User",
        role=Role.ADMIN,
        hashed_password=get_password_hash("admin123!"),
        created_at=datetime.now(timezone.utc),
    )
    create_demo_user(demo_admin)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Production-grade Async RAG API with RBAC",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
)

app.include_router(router)


@app.get("/health", tags=["Health"])
async def health():
    """Root health check."""
    return {"status": "healthy", "version": settings.APP_VERSION}
