"""JWT authentication handler."""
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from app.auth.models import Role, Token, TokenPayload, UserCreate, UserInDB, UserResponse
from app.auth.rbac import create_demo_user, get_user_by_email
from app.config import get_settings
from app.core.exceptions import AuthenticationError
from app.core.logging import get_logger
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    get_password_hash,
    verify_password,
)

logger = get_logger(__name__)
settings = get_settings()


class AuthService:
    """Authentication service with JWT handling."""

    @staticmethod
    async def register_user(user_create: UserCreate) -> UserInDB:
        """Register a new user."""
        if get_user_by_email(user_create.email):
            raise AuthenticationError("Email already registered")

        hashed_password = get_password_hash(user_create.password)
        user_in_db = UserInDB(
            email=user_create.email,
            full_name=user_create.full_name,
            role=user_create.role,
            hashed_password=hashed_password,
            created_at=datetime.now(timezone.utc),
        )
        create_demo_user(user_in_db)
        logger.info("User registered", user_id=str(user_in_db.id), email=user_in_db.email)
        return user_in_db

    @staticmethod
    async def authenticate_user(email: str, password: str) -> Optional[UserInDB]:
        """Authenticate user credentials."""
        user = get_user_by_email(email)
        if not user:
            return None
        if not verify_password(password, user.hashed_password):
            return None
        return user

    @staticmethod
    async def login(email: str, password: str) -> Token:
        """Authenticate and issue tokens."""
        user = await AuthService.authenticate_user(email, password)
        if not user:
            raise AuthenticationError("Invalid credentials")

        token_data = {
            "sub": str(user.id),
            "email": user.email,
            "role": user.role.value,
        }

        access_token = create_access_token(token_data)
        refresh_token = create_refresh_token(token_data)

        logger.info("User logged in", user_id=str(user.id))
        return Token(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
        )

    @staticmethod
    async def refresh_access_token(refresh_token: str) -> Token:
        """Refresh access token using refresh token."""
        payload = decode_token(refresh_token)
        if not payload or payload.get("type") != "refresh":
            raise AuthenticationError("Invalid refresh token")

        user = get_user_by_id(payload.get("sub"))
        if not user or not user.is_active:
            raise AuthenticationError("User not found or inactive")

        token_data = {
            "sub": str(user.id),
            "email": user.email,
            "role": user.role.value,
        }

        new_access = create_access_token(token_data)
        new_refresh = create_refresh_token(token_data)

        return Token(
            access_token=new_access,
            refresh_token=new_refresh,
            expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
        )

    @staticmethod
    def get_user_response(user: UserInDB) -> UserResponse:
        """Convert DB user to response model."""
        from app.auth.models import ROLE_PERMISSIONS
        return UserResponse(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            is_active=user.is_active,
            role=user.role,
            permissions=list(ROLE_PERMISSIONS.get(user.role, set()))
        )
