"""Authentication and RBAC models."""
from enum import Enum
from typing import List, Optional, Set
from uuid import UUID, uuid4

from pydantic import BaseModel, EmailStr, Field


class Role(str, Enum):
    """RBAC roles."""
    ADMIN = "admin"
    USER = "user"
    VIEWER = "viewer"


class Permission(str, Enum):
    """Granular permissions."""
    # Document permissions
    DOCUMENT_UPLOAD = "document:upload"
    DOCUMENT_DELETE = "document:delete"
    DOCUMENT_READ = "document:read"
    DOCUMENT_PROCESS = "document:process"

    # Retrieval permissions
    RETRIEVE = "retrieve:query"
    RETRIEVE_ADMIN = "retrieve:admin"

    # System permissions
    USER_MANAGE = "user:manage"
    SYSTEM_CONFIG = "system:config"
    METRICS_READ = "metrics:read"


# Role-to-permissions mapping
ROLE_PERMISSIONS: dict[Role, Set[Permission]] = {
    Role.ADMIN: {
        Permission.DOCUMENT_UPLOAD,
        Permission.DOCUMENT_DELETE,
        Permission.DOCUMENT_READ,
        Permission.DOCUMENT_PROCESS,
        Permission.RETRIEVE,
        Permission.RETRIEVE_ADMIN,
        Permission.USER_MANAGE,
        Permission.SYSTEM_CONFIG,
        Permission.METRICS_READ,
    },
    Role.USER: {
        Permission.DOCUMENT_UPLOAD,
        Permission.DOCUMENT_DELETE,
        Permission.DOCUMENT_READ,
        Permission.DOCUMENT_PROCESS,
        Permission.RETRIEVE,
    },
    Role.VIEWER: {
        Permission.DOCUMENT_READ,
        Permission.RETRIEVE,
    },
}


class UserBase(BaseModel):
    """Base user model."""
    email: EmailStr
    full_name: Optional[str] = None
    is_active: bool = True
    role: Role = Role.VIEWER


class UserCreate(UserBase):
    """User creation model."""
    password: str = Field(..., min_length=8)


class UserInDB(UserBase):
    """User model as stored in database."""
    id: UUID = Field(default_factory=uuid4)
    hashed_password: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class UserResponse(UserBase):
    """User response model (no sensitive data)."""
    id: UUID
    permissions: List[Permission] = []

    class Config:
        from_attributes = True


class Token(BaseModel):
    """Token response model."""
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class TokenPayload(BaseModel):
    """Token payload model."""
    sub: Optional[str] = None  # user_id
    role: Optional[Role] = None
    permissions: List[Permission] = []
    type: Optional[str] = None


class LoginRequest(BaseModel):
    """Login request model."""
    email: EmailStr
    password: str
