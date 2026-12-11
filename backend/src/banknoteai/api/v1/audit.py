"""Audit routes: list events, verify chain."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from ..deps import AuditService, audit_service, require_role
from .schemas import AuditEventResponse, AuditVerifyResponse

router = APIRouter()


@router.get("/", response_model=list[AuditEventResponse], summary="List audit events")
def list_audit(
    audit: Annotated[AuditService, Depends(audit_service)],
    actor: Annotated[Any, Depends(require_role(("AUDITOR", "ADMIN", "SUPERVISOR")))] = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    action: str | None = Query(None),
) -> list[AuditEventResponse]:
    events = audit.list(actor=actor, limit=limit, offset=offset, action=action)
    return [
        AuditEventResponse(
            seq=e.seq,
            actor=e.actor,
            actor_role=e.actor_role,
            action=e.action,
            resource_type=e.resource_type,
            resource_id=e.resource_id,
            payload=e.payload or {},
            prev_hash=e.prev_hash,
            event_hash=e.event_hash,
            occurred_at=e.occurred_at,
        )
        for e in events
    ]


@router.get(
    "/verify", response_model=AuditVerifyResponse, summary="Verify the tamper-evident audit chain"
)
def verify_chain(
    audit: Annotated[AuditService, Depends(audit_service)],
    actor: Annotated[Any, Depends(require_role(("AUDITOR", "ADMIN")))] = None,
) -> AuditVerifyResponse:
    result = audit.verify(actor=actor)
    return AuditVerifyResponse(**result)
