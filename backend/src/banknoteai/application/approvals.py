"""Maker-checker approval workflow."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ..domain.errors import MakerCheckerError, NotAuthorizedError, PolicyViolation
from ..infrastructure.db.models import ApprovalRequest
from .ports import UnitOfWork

UowFactory = Callable[[], UnitOfWork]


class ApprovalService:
    def __init__(self, uow_factory: UowFactory, *, registry_service, model_service) -> None:
        self.uow_factory = uow_factory
        self.registry_service = registry_service
        self.model_service = model_service

    # ------------------------------------------------------------------
    def list_pending(self, actor: Any) -> Sequence[ApprovalRequest]:
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may inspect the approval queue")
        with self.uow_factory() as uow:
            return uow.approvals.list(status="PENDING")

    def list_all(self, actor: Any, limit: int = 100) -> Sequence[ApprovalRequest]:
        if actor.role not in ("ADMIN", "AUDITOR"):
            raise NotAuthorizedError("insufficient role")
        with self.uow_factory() as uow:
            return uow.approvals.list(limit=limit)

    # ------------------------------------------------------------------
    def decide(
        self,
        *,
        approval_id: str,
        checker: Any,
        approve: bool,
        comment: str | None = None,
    ) -> ApprovalRequest:
        if checker.role != "ADMIN":
            raise NotAuthorizedError("only administrators may approve changes")
        if not approve and not (comment and comment.strip()):
            raise PolicyViolation("a rejection comment is required")

        with self.uow_factory() as uow:
            approval = uow.approvals.get(approval_id)
            if approval is None:
                raise PolicyViolation("approval request not found")
            if approval.status != "PENDING":
                raise PolicyViolation(f"approval request is already {approval.status}")
            if approval.maker_id == checker.id:
                raise MakerCheckerError("the maker of a change may not approve it")

            approval.checker_id = checker.id
            if approve:
                if approval.kind == "registry.upsert":
                    self.registry_service.apply_approval(approval, uow=uow)
                elif approval.kind == "model.activate":
                    self.model_service.apply_activation(approval, uow=uow)
                else:  # pragma: no cover - guarded at creation
                    raise PolicyViolation(f"unsupported approval kind {approval.kind}")

            uow.approvals.decide(
                approval,
                checker_id=checker.id,
                status="APPROVED" if approve else "REJECTED",
                comment=comment,
            )
            uow.audit.append(
                actor=checker.username,
                actor_role=checker.role,
                action="approval.decided",
                resource_type=approval.resource_type,
                resource_id=approval.resource_id,
                payload={
                    "approval_id": approval.id,
                    "kind": approval.kind,
                    "decision": approval.status,
                    "maker_id": approval.maker_id,
                    "comment": comment or "",
                },
            )
            uow.commit()
            return approval
