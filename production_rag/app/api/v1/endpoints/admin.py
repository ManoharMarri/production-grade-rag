"""Admin endpoints with RBAC."""
from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.models import Permission, Role, UserCreate, UserInDB, UserResponse
from app.auth.rbac import require_permissions, require_role
from app.auth.jwt_handler import AuthService
from app.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/admin", tags=["Admin"])


@router.post(
    "/users",
    response_model=UserResponse,
    summary="Create user",
    description="Admin only: Create a new user account."
)
async def create_user(
    user_create: UserCreate,
    current_user: UserInDB = Depends(require_role(Role.ADMIN))
):
    """Create new user (admin only)."""
    try:
        user = await AuthService.register_user(user_create)
        return AuthService.get_user_response(user)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@router.get(
    "/users",
    summary="List users",
    description="Admin only: List all users."
)
async def list_users(
    current_user: UserInDB = Depends(require_role(Role.ADMIN)),
    skip: int = 0,
    limit: int = 50
):
    """List all users (admin only)."""
    from app.auth.rbac import _USERS_DB
    users = list(_USERS_DB.values())
    return {
        "items": [AuthService.get_user_response(u) for u in users[skip:skip + limit]],
        "total": len(users)
    }


@router.get(
    "/health",
    summary="System health",
    description="Check system component health."
)
async def health_check(
    current_user: UserInDB = Depends(require_permissions([Permission.METRICS_READ]))
):
    """System health check."""
    from datetime import datetime, timezone
    from app.config import get_settings

    settings = get_settings()

    components = {
        "api": "healthy",
        "auth": "healthy",
        "vector_store": "unknown",  # Would check actual connection
        "llm": "unknown",
    }

    return {
        "status": "healthy",
        "version": settings.APP_VERSION,
        "components": components,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
