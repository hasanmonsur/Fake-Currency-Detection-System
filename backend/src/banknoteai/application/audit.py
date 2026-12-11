"""Audit trail queries and chain verification."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..domain.audit import verify_chain
from ..domain.errors import NotAuthorizedError
from .ports import UnitOfWork

UowFactory = Callable[[], UnitOfWork]


class AuditService:
    def __init__(self, uow_factory: UowFactory) -> None:
        self.uow_factory = uow_factory

    def list(self, actor: Any, *, limit: int = 100, offset: int = 0, action: str | None = None):
        if actor.role not in ("AUDITOR", "ADMIN", "SUPERVISOR"):
            raise NotAuthorizedError("insufficient role to read the audit trail")
        with self.uow_factory() as uow:
            return uow.audit.list(limit=limit, offset=offset, action=action)

    def verify(self, actor: Any) -> dict[str, Any]:
        if actor.role not in ("AUDITOR", "ADMIN"):
            raise NotAuthorizedError("insufficient role to verify the audit chain")
        with self.uow_factory() as uow:
            events = uow.audit.all_for_verification()
            rows = [
                {
                    "seq": event.seq,
                    "payload": event.payload,
                    "prev_hash": event.prev_hash,
                    "event_hash": event.event_hash,
                }
                for event in events
            ]
        ok, broken_at = verify_chain(rows, start_seq=1)
        return {
            "ok": ok,
            "events": len(rows),
            "broken_at": broken_at,
            "head_hash": rows[-1]["event_hash"] if rows else None,
        }
