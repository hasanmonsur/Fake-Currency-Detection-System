"""Currency registry routes: list profiles, get profile, propose upsert, decide approval."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status

from ..deps import (
    RegistryService,
    registry_service,
    require_permission,
)
from .schemas import (
    ApprovalRequestResponse,
    CurrencyProfileResponse,
    ProfileListItem,
    ProposeProfileRequest,
)

router = APIRouter()


@router.get(
    "/profiles", response_model=list[ProfileListItem], summary="List supported currency profiles"
)
def list_profiles(
    registry: Annotated[RegistryService, Depends(registry_service)],
    actor: Annotated[Any, Depends(require_permission("registry:read"))],
) -> list[ProfileListItem]:
    profiles = registry.list_profiles()
    return [
        ProfileListItem(
            key=p.key,
            code=p.code,
            denomination=p.denomination,
            series=p.series,
            profile_version=p.profile_version,
            enabled=p.enabled,
        )
        for p in profiles
    ]


@router.get(
    "/profiles/{key}",
    response_model=CurrencyProfileResponse,
    summary="Get a currency profile by key",
)
def get_profile(
    key: str,
    registry: Annotated[RegistryService, Depends(registry_service)],
    actor: Annotated[Any, Depends(require_permission("registry:detail"))],
) -> CurrencyProfileResponse:
    profile = registry.get(key)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"profile {key} not found"
        )
    return CurrencyProfileResponse(**profile.to_dict())


@router.post(
    "/profiles/propose",
    response_model=ApprovalRequestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Propose a registry upsert",
)
def propose_upsert(
    payload: ProposeProfileRequest,
    registry: Annotated[RegistryService, Depends(registry_service)],
    actor: Annotated[Any, Depends(require_permission("registry:write"))],
) -> ApprovalRequestResponse:
    try:
        approval = registry.propose_upsert(
            payload=payload.model_dump(exclude_unset=True), maker=actor
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return ApprovalRequestResponse(
        id=approval.id,
        kind=approval.kind,
        resource_type=approval.resource_type,
        resource_id=approval.resource_id,
        status=approval.status,
        maker_id=approval.maker_id,
        checker_id=approval.checker_id,
        comment=approval.comment,
        decided_at=approval.decided_at,
        created_at=approval.created_at,
    )
