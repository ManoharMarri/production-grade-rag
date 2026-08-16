"""RBAC implementation with permission checking."""
from functools import wraps
from typing import Callable, List, Set

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.auth.models import Permission, ROLE_PERMISSIONS, Role, TokenPayload, UserInDB
from app.core.exceptions import credentials_exception, permission_exception
from app.core.logging import get_logger
from app.core.security import decode_token

logger = get_logger(__name__)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


# In-memory user store for demo - replace with real DB
_USERS_DB: dict[str, UserInDB] = {}


def get_user_by_email(email: str) -> UserInDB | None:
    """Get user by email from database."""
    return _USERS_DB.get(email)


def get_user_by_id(user_id: str) -> UserInDB | None:
    """Get user by ID from database."""
    for user in _USERS_DB.values():
        if str(user.id) == user_id:
            return user
    return None


def create_demo_user(user: UserInDB) -> None:
    """Create a demo user (for initialization)."""
    _USERS_DB[user.email] = user


async def get_current_user(token: str = Depends(oauth2_scheme)) -> UserInDB:
    """Dependency to get current authenticated user."""
    payload = decode_token(token)
    if not payload:
        raise credentials_exception()

    token_data = TokenPayload(**payload)
    if token_data.type != "access":
        raise credentials_exception()

    user = get_user_by_id(token_data.sub)
    if not user or not user.is_active:
        raise credentials_exception()

    logger.info("User authenticated", user_id=str(user.id), email=user.email)
    return user


async def get_current_active_user(
    current_user: UserInDB = Depends(get_current_user)
) -> UserInDB:
    """Dependency to get current active user."""
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is deactivated"
        )
    return current_user


def require_permissions(required_permissions: List[Permission]) -> Callable:
    """Decorator/dependency factory to require specific permissions."""
    required_set = set(required_permissions)

    async def permission_checker(
        current_user: UserInDB = Depends(get_current_active_user)
    ) -> UserInDB:
        user_permissions = ROLE_PERMISSIONS.get(current_user.role, set())

        if not required_set.issubset(user_permissions):
            logger.warning(
                "Permission denied",
                user_id=str(current_user.id),
                required=list(required_set),
                granted=list(user_permissions)
            )
            raise permission_exception()

        return current_user

    return permission_checker


def require_role(required_role: Role) -> Callable:
    """Dependency factory to require a minimum role level."""
    role_hierarchy = [Role.VIEWER, Role.USER, Role.ADMIN]

    async def role_checker(
        current_user: UserInDB = Depends(get_current_active_user)
    ) -> UserInDB:
        user_level = role_hierarchy.index(current_user.role)
        required_level = role_hierarchy.index(required_role)

        if user_level < required_level:
            raise permission_exception()

        return current_user

    return role_checker


class PermissionChecker:
    """Class-based permission checker for fine-grained control."""

    def __init__(self, permissions: List[Permission]):
        self.permissions = set(permissions)

    async def __call__(
        self, current_user: UserInDB = Depends(get_current_active_user)
    ) -> UserInDB:
        user_perms = ROLE_PERMISSIONS.get(current_user.role, set())
        if not self.permissions.issubset(user_perms):
            raise permission_exception()
        return current_user
