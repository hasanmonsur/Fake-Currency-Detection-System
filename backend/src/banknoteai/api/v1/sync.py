"""Synchronisation routes: flush outbox to central platform."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query

from ..deps import SyncService, require_permission, sync_service
from .schemas import DeadLetterListResponse, DeadLetterMessageResponse, SyncResponse

router = APIRouter()


@router.post("/events")
def receive_event(
    payload: dict,
    sync: Annotated[SyncService, Depends(sync_service)],
    actor: Annotated[Any, Depends(require_permission("sync:run"))],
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


@router.get(
    "/dead-letter",
    response_model=DeadLetterListResponse,
    summary="List outbox messages that exhausted their retry budget",
)
def list_dead_letter(
    sync: Annotated[SyncService, Depends(sync_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
    limit: int = Query(50, ge=1, le=200),
) -> DeadLetterListResponse:
    try:
        messages = sync.dead_letter(actor=actor, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=403, detail="insufficient role") from exc
    return DeadLetterListResponse(
        items=[DeadLetterMessageResponse.model_validate(m) for m in messages],
        limit=limit,
    )


@router.post(
    "/dead-letter/{message_id}/requeue",
    response_model=DeadLetterMessageResponse,
    summary="Return a dead-lettered outbox message to the retry queue",
)
def requeue_dead_letter(
    sync: Annotated[SyncService, Depends(sync_service)],
    actor: Annotated[Any, Depends(require_permission("sync:run"))],
    message_id: str,
) -> DeadLetterMessageResponse:
    try:
        message = sync.requeue(message_id=message_id, actor=actor)
    except Exception as exc:
        from ...domain.errors import NotAuthorizedError

        status_code = 403 if isinstance(exc, NotAuthorizedError) else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    return DeadLetterMessageResponse.model_validate(message)


@router.post(
    "/flush",
    response_model=SyncResponse,
    summary="Flush pending outbox messages to the central platform",
)
def flush_sync(
    sync: Annotated[SyncService, Depends(sync_service)],
    actor: Annotated[Any, Depends(require_permission("sync:run"))] = None,
    batch_size: int = Query(50, ge=1, le=500),
) -> SyncResponse:
    from ...application.sync import HttpSyncTransport

    settings = sync.settings
    if not settings.sync_enabled or not settings.central_api_url:
        raise HTTPException(status_code=503, detail="central synchronization is not configured")
    transport = HttpSyncTransport(settings.central_api_url, token=settings.central_api_token)
    result = sync.flush(transport, batch_size=batch_size)
    return SyncResponse(**result)
