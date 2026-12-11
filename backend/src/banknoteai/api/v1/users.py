"""Administrator account management with audited changes."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ...domain.enums import ActorRole
from ...infrastructure.db.models import User
from ...infrastructure.security.passwords import hash_password
from ..deps import AuthService, auth_service, require_role
from .schemas import UserResponse

router = APIRouter()


class CreateUser(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    email: str
    password: str = Field(min_length=12)
    role: ActorRole = ActorRole.OPERATOR


def response(user):
    return UserResponse(id=user.id, username=user.username, role=user.role, active=user.active)


@router.get("/", response_model=list[UserResponse])
def list_users(
    auth: Annotated[AuthService, Depends(auth_service)],
    actor: Annotated[Any, Depends(require_role(("ADMIN",)))],
):
    with auth.uow_factory() as uow:
        return [response(u) for u in uow.users.list()]


@router.post("/", response_model=UserResponse, status_code=201)
def create_user(
    payload: CreateUser,
    auth: Annotated[AuthService, Depends(auth_service)],
    actor: Annotated[Any, Depends(require_role(("ADMIN",)))],
):
    with auth.uow_factory() as uow:
        if uow.users.by_username(payload.username):
            raise HTTPException(status_code=409, detail="username already exists")
        user = uow.users.add(
            User(
                username=payload.username,
                email=payload.email,
                password_hash=hash_password(payload.password),
                role=payload.role.value,
                active=True,
            )
        )
        uow.audit.append(
            actor=actor.username,
            actor_role=actor.role,
            action="user.created",
            resource_type="user",
            resource_id=user.id,
            payload={"username": user.username, "role": user.role},
        )
        uow.commit()
        return response(user)
