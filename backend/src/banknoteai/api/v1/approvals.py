"""Approval queue; all mutation passes through the maker-checker service."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException

from ...domain.errors import NotAuthorizedError, PolicyViolation
from ..deps import ApprovalService, approval_service, require_permission
from .schemas import ApprovalDecideRequest, ApprovalRequestResponse, ApprovalUpdateRequest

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


@router.get("/{approval_id}", response_model=ApprovalRequestResponse)
def get_approval(
    approval_id: str,
    service: Annotated[ApprovalService, Depends(approval_service)],
    actor: Annotated[Any, Depends(require_permission("approval:read"))],
):
    try:
        return response(service.get_approval(approval_id=approval_id, actor=actor))
    except NotAuthorizedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except PolicyViolation as exc:
        code = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.patch("/{approval_id}", response_model=ApprovalRequestResponse)
def update_approval(
    approval_id: str,
    payload: ApprovalUpdateRequest,
    service: Annotated[ApprovalService, Depends(approval_service)],
    actor: Annotated[Any, Depends(require_permission("registry:approve"))],
):
    try:
        return response(
            service.update_pending(approval_id=approval_id, actor=actor, payload=payload.payload)
        )
    except NotAuthorizedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except PolicyViolation as exc:
        code = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{approval_id}", status_code=204)
def delete_approval(
    approval_id: str,
    service: Annotated[ApprovalService, Depends(approval_service)],
    actor: Annotated[Any, Depends(require_permission("registry:approve"))],
):
    try:
        service.delete_pending(approval_id=approval_id, actor=actor)
    except NotAuthorizedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except PolicyViolation as exc:
        code = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return None
