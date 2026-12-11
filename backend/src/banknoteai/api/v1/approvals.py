"""Approval queue; all mutation passes through the maker-checker service."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException

from ..deps import ApprovalService, approval_service, require_permission
from .schemas import ApprovalDecideRequest, ApprovalRequestResponse

router = APIRouter()


def response(row):
    return ApprovalRequestResponse(
        **{name: getattr(row, name) for name in ApprovalRequestResponse.model_fields}
    )


@router.get("/", response_model=list[ApprovalRequestResponse])
def list_approvals(
    service: Annotated[ApprovalService, Depends(approval_service)],
    actor: Annotated[Any, Depends(require_permission("approval:read"))],
):
    return [response(row) for row in service.list_all(actor)]


@router.post("/{approval_id}/decide", response_model=ApprovalRequestResponse)
def decide(
    approval_id: str,
    payload: ApprovalDecideRequest,
    service: Annotated[ApprovalService, Depends(approval_service)],
    actor: Annotated[Any, Depends(require_permission("registry:approve"))],
):
    try:
        return response(
            service.decide(
                approval_id=approval_id,
                checker=actor,
                approve=payload.approve,
                comment=payload.comment,
            )
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
