"""Model management routes: register, activate, rollback, list."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from ...domain.errors import NotAuthorizedError, PolicyViolation
from ..deps import (
    ApprovalService,
    ModelService,
    approval_service,
    model_service,
    require_permission,
)
from .schemas import (
    ActivationCheckResponse,
    ApprovalRequestResponse,
    ModelVersionResponse,
)

router = APIRouter()


@router.post(
    "/register",
    response_model=ModelVersionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new model version (maker-checker)",
)
def register_model(
    manifest: UploadFile = File(...),
    artifact: UploadFile = File(...),
    signature: str = "",
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:write"))] = None,
) -> ModelVersionResponse:
    manifest_bytes = manifest.file.read(1024 * 1024 + 1)
    artifact_bytes = artifact.file.read(256 * 1024 * 1024 + 1)
    if len(manifest_bytes) > 1024 * 1024 or len(artifact_bytes) > 256 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="model upload exceeds limit")
    try:
        model_version, _approval = model.register(
            actor=actor,
            manifest_bytes=manifest_bytes,
            signature=signature,
            artifact=artifact_bytes,
            filename=artifact.filename or "model.onnx",
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _to_response(model_version)


@router.post(
    "/activate/{model_id}",
    response_model=ModelVersionResponse,
    summary="Activate a registered model (checker)",
)
def activate_model(
    model_id: str,
    approvals: Annotated[ApprovalService, Depends(approval_service)],
    actor: Annotated[Any, Depends(require_permission("model:activate"))] = None,
) -> ModelVersionResponse:
    with approvals.uow_factory() as uow:
        pending = [
            a for a in uow.approvals.pending_for("model.activate") if a.resource_id == model_id
        ]
    if not pending:
        raise HTTPException(status_code=404, detail="pending model approval not found")
    try:
        approvals.decide(approval_id=pending[0].id, checker=actor, approve=True)
        with approvals.uow_factory() as uow:
            return _to_response(uow.models.get(model_id))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/rollback/{kind}",
    response_model=ApprovalRequestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Propose a rollback to the previous active model (checker approval required)",
)
def rollback_model(
    kind: str,
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:write"))] = None,
) -> ApprovalRequestResponse:
    try:
        approval = model.propose_rollback(kind=kind, actor=actor)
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
        payload=approval.payload or {},
        decided_at=approval.decided_at,
        created_at=approval.created_at,
    )


@router.delete(
    "/{model_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a non-active model version and purge its artifact (audited)",
)
def delete_model(
    model_id: str,
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:write"))] = None,
):
    try:
        model.delete_model(model_id=model_id, actor=actor)
    except NotAuthorizedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except PolicyViolation as exc:
        code = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return None


@router.post(
    "/{model_id}/suspend",
    response_model=ModelVersionResponse,
    summary="Suspend the active model immediately (audited, fail-closed)",
)
def suspend_model(
    model_id: str,
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:activate"))] = None,
) -> ModelVersionResponse:
    try:
        return _to_response(model.suspend(model_id=model_id, actor=actor))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{model_id}/propose-activation",
    response_model=ApprovalRequestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Propose (re)activation of a suspended/superseded model for checker approval",
)
def propose_activation(
    model_id: str,
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:write"))] = None,
) -> ApprovalRequestResponse:
    try:
        approval = model.propose_activation(model_id=model_id, actor=actor)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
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


@router.get(
    "/{model_id}/activation-check",
    response_model=ActivationCheckResponse,
    summary="Live activation eligibility preview (signature, digest, binding, lifecycle)",
)
def activation_check(
    model_id: str,
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:read"))] = None,
) -> ActivationCheckResponse:
    try:
        return ActivationCheckResponse(**model.activation_check(model_id=model_id))
    except PolicyViolation as exc:
        code = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.get("/", response_model=list[ModelVersionResponse], summary="List model versions")
def list_models(
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:read"))] = None,
    kind: str | None = Query(None),
) -> list[ModelVersionResponse]:
    items = model.list(kind=kind)
    return [_to_response(m) for m in items]


@router.get(
    "/active/{kind}",
    response_model=ModelVersionResponse | None,
    summary="Get active model for a kind",
)
def active_model(
    kind: str,
    model: Annotated[ModelService, Depends(model_service)] = None,
    actor: Annotated[Any, Depends(require_permission("model:read"))] = None,
) -> ModelVersionResponse | None:
    mv = model.active(kind=kind)
    return _to_response(mv) if mv else None


def _to_response(mv: Any) -> ModelVersionResponse:
    return ModelVersionResponse(
        id=mv.id,
        name=mv.name,
        version=mv.version,
        kind=mv.kind,
        sha256=mv.sha256,
        signing_key_id=mv.signing_key_id,
        storage_key=mv.storage_key,
        manifest=mv.manifest or {},
        metrics=mv.metrics or {},
        status=mv.status,
        activated_at=mv.activated_at,
        activated_by=mv.activated_by,
        created_at=mv.created_at,
    )
