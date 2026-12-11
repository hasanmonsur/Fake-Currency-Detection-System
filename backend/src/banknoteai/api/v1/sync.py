"""Synchronisation routes: flush outbox to central platform."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query

from ..deps import SyncService, require_role, sync_service
from .schemas import SyncResponse

router = APIRouter()


@router.post("/events")
def receive_event(
    payload: dict,
    sync: Annotated[SyncService, Depends(sync_service)],
    actor: Annotated[Any, Depends(require_role(("ADMIN", "SERVICE")))],
    idempotency_key: Annotated[str, Header(min_length=1, max_length=128)],
):
    import json

    from sqlalchemy import select

    from ...domain.audit import canonical_payload
    from ...infrastructure.db.models import InboxEvent
    from ...infrastructure.security.crypto import sha256_hex

    if len(json.dumps(payload).encode()) > 1024 * 1024:
        raise HTTPException(status_code=413, detail="event exceeds limit")
    digest = sha256_hex(canonical_payload(payload))
    with sync.uow_factory() as uow:
        existing = uow.session.scalar(
            select(InboxEvent).where(InboxEvent.idempotency_key == idempotency_key)
        )
        if existing is not None:
            if existing.payload_sha256 != digest or existing.sender_id != actor.id:
                raise HTTPException(status_code=409, detail="idempotency key conflict")
            return {"accepted": True, "duplicate": True}
        uow.session.add(
            InboxEvent(
                idempotency_key=idempotency_key,
                sender_id=actor.id,
                payload=payload,
                payload_sha256=digest,
            )
        )
        uow.audit.append(
            actor=actor.username,
            actor_role=actor.role,
            action="sync.received",
            resource_type="sync_event",
            resource_id=idempotency_key,
            payload={"sha256": digest},
        )
        uow.commit()
    return {"accepted": True, "duplicate": False}


@router.post(
    "/flush",
    response_model=SyncResponse,
    summary="Flush pending outbox messages to the central platform",
)
def flush_sync(
    sync: Annotated[SyncService, Depends(sync_service)],
    actor: Annotated[Any, Depends(require_role(("ADMIN", "SERVICE")))] = None,
    batch_size: int = Query(50, ge=1, le=500),
) -> SyncResponse:
    from ...application.sync import HttpSyncTransport

    settings = sync.settings
    if not settings.sync_enabled or not settings.central_api_url:
        raise HTTPException(status_code=503, detail="central synchronization is not configured")
    transport = HttpSyncTransport(settings.central_api_url, token=settings.central_api_token)
    result = sync.flush(transport, batch_size=batch_size)
    return SyncResponse(**result)
