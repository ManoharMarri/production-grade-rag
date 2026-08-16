"""Authentication endpoints."""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from app.auth.jwt_handler import AuthService
from app.auth.models import LoginRequest, Token, UserCreate, UserResponse
from app.auth.rbac import get_current_active_user
from app.core.exceptions import AuthenticationError
from app.core.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register new user"
)
async def register(user_create: UserCreate):
    """Register a new user account."""
    try:
        user = await AuthService.register_user(user_create)
        return AuthService.get_user_response(user)
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@router.post(
    "/login",
    response_model=Token,
    summary="Login"
)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """Login with email and password."""
    try:
        token = await AuthService.login(form_data.username, form_data.password)
        return token
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"},
        )


@router.post(
    "/refresh",
    response_model=Token,
    summary="Refresh token"
)
async def refresh_token(refresh_token: str):
    """Refresh access token."""
    try:
        token = await AuthService.refresh_access_token(refresh_token)
        return token
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(e)
        )


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current user"
)
async def get_me(current_user: UserInDB = Depends(get_current_active_user)):
    """Get current authenticated user."""
    return AuthService.get_user_response(current_user)
