"""Administrator account lifecycle and the server-authoritative role catalogue."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...application.users import UserManagementService
from ...domain.enums import ActorRole
from ...infrastructure.security.rbac import Permission, permissions_for
from ..deps import require_permission, user_management_service
from .schemas import UserResponse

router = APIRouter()
Admin = Annotated[Any, Depends(require_permission(Permission.USER_MANAGE))]
Service = Annotated[UserManagementService, Depends(user_management_service)]


class CreateUser(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    email: str = Field(min_length=3, max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=12, max_length=128)
    role: ActorRole = ActorRole.OPERATOR
    must_change_password: bool = True


class UpdateUser(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str | None = Field(default=None, max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    role: ActorRole | None = None
    active: bool | None = None

    @field_validator("email", "role", "active")
    @classmethod
    def no_null_updates(cls, value):
        if value is None:
            raise ValueError("updated values cannot be null")
        return value


class ResetPassword(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=12, max_length=128)


class UserListResponse(BaseModel):
    items: list[UserResponse]
    total: int
    limit: int
    offset: int


ROLE_DESCRIPTIONS = {
    "ADMIN": "Manage people, devices, registry and models; approve changes made by another administrator.",
    "SUPERVISOR": "Review escalated decisions, oversee operations and manage capture devices.",
    "AUDITOR": "Inspect decisions, audit records and approval history with read-only access.",
    "OPERATOR": "Capture banknotes and view your own decisions without restricted feature diagnostics.",
    "SERVICE": "Run machine capture and synchronization workflows; no user administration.",
}


@router.get("/roles")
def roles(actor: Admin):
    return [
        {
            "name": role.value,
            "description": ROLE_DESCRIPTIONS[role.value],
            "permissions": sorted(str(p) for p in permissions_for(role)),
        }
        for role in ActorRole
    ]


@router.get("/", response_model=UserListResponse)
def list_users(
    service: Service,
    actor: Admin,
    search: str = Query("", max_length=255),
    role: ActorRole | None = None,
    active: bool | None = None,
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    return service.list(actor, search=search, role=role, active=active, limit=limit, offset=offset)


@router.post("/", response_model=UserResponse, status_code=201)
def create_user(payload: CreateUser, service: Service, actor: Admin):
    return service.create(actor, **payload.model_dump())


@router.get("/{user_id}", response_model=UserResponse)
def get_user(user_id: str, service: Service, actor: Admin):
    return service.get(actor, user_id)


@router.patch("/{user_id}", response_model=UserResponse)
def update_user(user_id: str, payload: UpdateUser, service: Service, actor: Admin):
    return service.update(actor, user_id, payload.model_dump(exclude_unset=True))


@router.post("/{user_id}/password", status_code=status.HTTP_204_NO_CONTENT)
def reset_password(user_id: str, payload: ResetPassword, service: Service, actor: Admin):
    service.reset_password(actor, user_id, payload.password)


@router.post("/{user_id}/revoke-sessions", status_code=status.HTTP_204_NO_CONTENT)
def revoke_sessions(user_id: str, service: Service, actor: Admin):
    service.revoke_sessions(actor, user_id)
