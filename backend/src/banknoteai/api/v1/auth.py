"""Authentication routes: login, refresh, logout, bootstrap."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field

from ...application.users import UserManagementService, user_view
from ...config import Settings, get_settings
from ..deps import (
    AuthService,
    auth_service,
    get_current_user,
    user_management_service,
)
from .schemas import (
    BootstrapUserRequest,
    LoginRequest,
    LoginResponse,
    LogoutRequest,
    RefreshRequest,
    UserResponse,
)

router = APIRouter()


@router.post("/login", response_model=LoginResponse, summary="Operator login")
def login(
    payload: LoginRequest,
    auth: Annotated[AuthService, Depends(auth_service)],
) -> LoginResponse:
    try:
        result = auth.login(payload.username, payload.password)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    return LoginResponse(**result)


@router.post("/refresh", response_model=LoginResponse, summary="Refresh access token")
def refresh(
    payload: RefreshRequest,
    auth: Annotated[AuthService, Depends(auth_service)],
) -> LoginResponse:
    try:
        result = auth.refresh(payload.refresh_token)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    return LoginResponse(**result)


@router.post(
    "/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Logout / revoke refresh token"
)
def logout(
    payload: LogoutRequest,
    auth: Annotated[AuthService, Depends(auth_service)],
) -> None:
    auth.logout(payload.refresh_token)


@router.get("/me", response_model=UserResponse, summary="Current user profile")
def me(user: Annotated[Any, Depends(get_current_user)]) -> UserResponse:
    return UserResponse(**user_view(user))


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)


@router.post("/password", response_model=LoginResponse)
def change_password(
    payload: ChangePasswordRequest,
    user: Annotated[Any, Depends(get_current_user)],
    service: Annotated[UserManagementService, Depends(user_management_service)],
    auth: Annotated[AuthService, Depends(auth_service)],
):
    service.change_password(user, payload.current_password, payload.new_password)
    return LoginResponse(**auth.login(user.username, payload.new_password))


@router.post(
    "/bootstrap",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Bootstrap first admin user (no auth required)",
)
def bootstrap(
    payload: BootstrapUserRequest,
    auth: Annotated[AuthService, Depends(auth_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    x_bootstrap_token: Annotated[str | None, Header()] = None,
) -> UserResponse:
    import secrets

    if settings.bootstrap_token and not secrets.compare_digest(
        x_bootstrap_token or "", settings.bootstrap_token
    ):
        raise HTTPException(status_code=403, detail="invalid bootstrap token")
    from ...domain.enums import ActorRole

    try:
        role = ActorRole(payload.role)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"invalid role {payload.role!r}"
        ) from exc
    try:
        user = auth.bootstrap_user(
            username=payload.username,
            email=payload.email,
            password=payload.password,
            role=role,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return UserResponse(**user_view(user))
