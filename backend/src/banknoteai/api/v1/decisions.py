"""Decision routes: analyze upload, list decisions, get decision, dashboard."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from ..deps import (
    AuthenticationService,
    ReviewService,
    authentication_service,
    require_permission,
    review_service,
)
from .schemas import (
    DashboardResponse,
    DecisionListResponse,
    DecisionReplayResponse,
    DecisionReportResponse,
    DecisionResponse,
    DenominationCountsResponse,
    ReviewDecisionRequest,
)

router = APIRouter()


@router.post(
    "/analyze",
    response_model=DecisionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Analyze an uploaded banknote image",
)
def analyze_upload(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
    profile_key: str,
    file: UploadFile = File(...),
    content_type: str = "image/jpeg",
) -> DecisionResponse:
    # Read at most one byte beyond the limit to bound memory before decoding.
    limit = auth.max_upload_bytes
    data = file.file.read(limit + 1)
    if not data or len(data) > limit:
        raise HTTPException(status_code=413, detail="image exceeds upload limit or is empty")
    content_type = file.content_type or content_type
    if content_type not in auth.allowed_image_types:
        raise HTTPException(status_code=415, detail="unsupported image type")
    try:
        record, decision = auth.analyze_upload(
            profile_key=profile_key,
            image_bytes=data,
            content_type=content_type,
            actor=actor,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _to_response(record, actor)


@router.post(
    "/analyze-multiview",
    response_model=DecisionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Analyze a note from several security-feature views (1-6 images)",
)
def analyze_multiview(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
    profile_key: str,
    files: list[UploadFile] = File(...),
) -> DecisionResponse:
    """Upload up to six close-up security-feature views of one note.

    Unlike ``/analyze`` this path can evaluate the multi-view authenticity
    model. It stores every view as evidence and aggregates the per-view
    counterfeit probabilities into one decision.
    """
    if not files:
        raise HTTPException(status_code=400, detail="at least one view is required")
    if len(files) > 6:
        raise HTTPException(status_code=400, detail="at most six views may be submitted")
    limit = auth.max_upload_bytes
    views: list[tuple[bytes, str]] = []
    for upload in files:
        data = upload.file.read(limit + 1)
        if not data or len(data) > limit:
            raise HTTPException(status_code=413, detail="image exceeds upload limit or is empty")
        content_type = upload.content_type or "image/jpeg"
        if content_type not in auth.allowed_image_types:
            raise HTTPException(status_code=415, detail="unsupported image type")
        views.append((data, content_type))
    try:
        record, decision = auth.analyze_multiview(profile_key=profile_key, views=views, actor=actor)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _to_response(record, actor)


@router.get("/", response_model=DecisionListResponse, summary="List decisions")
def list_decisions(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
    result: str | None = Query(None),
    profile_key: str | None = Query(None),
    device_id: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> DecisionListResponse:
    records = auth.list_decisions(
        actor=actor,
        result=result,
        profile_key=profile_key,
        device_id=device_id,
        limit=limit,
        offset=offset,
    )
    return DecisionListResponse(
        items=[_to_response(r, actor) for r in records],
        limit=limit,
        offset=offset,
    )


@router.get("/dashboard", response_model=DashboardResponse, summary="24-hour decision dashboard")
def dashboard(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("dashboard:read"))],
) -> DashboardResponse:
    data = auth.dashboard()
    return DashboardResponse(**data)


@router.get("/export.csv", summary="Export decisions as CSV (audited)")
def export_decisions(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read:all"))],
    result: str | None = Query(None),
    profile_key: str | None = Query(None),
    limit: int = Query(1000, ge=1, le=10000),
):
    import csv
    import io

    from fastapi import Response

    records = auth.list_decisions(actor=actor, result=result, profile_key=profile_key, limit=limit)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id",
            "created_at",
            "profile_key",
            "profile_version",
            "result",
            "evidence_score",
            "policy_version",
            "operator_id",
            "device_id",
            "session_id",
            "reviewed_by",
            "review_outcome",
            "image_sha256",
        ]
    )
    for record in records:
        writer.writerow(
            [
                record.id,
                record.created_at.isoformat() if record.created_at else "",
                record.profile_key,
                record.profile_version,
                record.result,
                record.evidence_score,
                record.policy_version,
                record.operator_id or "",
                record.device_id or "",
                record.session_id or "",
                record.reviewed_by or "",
                record.review_outcome or "",
                record.image_sha256 or "",
            ]
        )
    with auth.uow_factory() as uow:
        uow.audit.append(
            actor=actor.username,
            actor_role=actor.role,
            action="decisions.exported",
            resource_type="decision_export",
            resource_id=None,
            payload={
                "rows": len(records),
                "result": result or "",
                "profile_key": profile_key or "",
            },
        )
        uow.commit()
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="decisions.csv"'},
    )


@router.get(
    "/reports/denomination-counts",
    response_model=DenominationCountsResponse,
    summary="Daily currency denomination counts + face value (audited)",
)
def denomination_counts(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
    day: date | None = Query(default=None, alias="date"),
) -> DenominationCountsResponse:
    result = auth.daily_denomination_counts(actor=actor, day=day or datetime.now(UTC).date())
    return DenominationCountsResponse(**result)


@router.get(
    "/reports/decisions",
    response_model=DecisionReportResponse,
    summary="Generate a printable decisions report (audited)",
)
def decision_report(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
    from_at: datetime | None = Query(default=None, alias="from"),
    to_at: datetime | None = Query(default=None, alias="to"),
    result: str | None = None,
    profile_key: str | None = None,
    device_id: str | None = None,
    limit: int = Query(default=1000, le=5000),
) -> DecisionReportResponse:
    report = auth.build_decision_report(
        actor=actor,
        from_at=from_at,
        to_at=to_at,
        result=result,
        profile_key=profile_key,
        device_id=device_id,
        limit=limit,
    )
    return DecisionReportResponse(
        generated_at=report["generated_at"],
        filters=report["filters"],
        total=report["total"],
        counts_by_result=report["counts_by_result"],
        counts_by_profile=report["counts_by_profile"],
        counts_by_device=report["counts_by_device"],
        items=[_to_response(record, actor) for record in report["records"]],
    )


@router.get("/{decision_id}", response_model=DecisionResponse, summary="Get a decision by ID")
def get_decision(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
    decision_id: str,
) -> DecisionResponse:
    try:
        record = auth.get_decision(decision_id, actor)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return _to_response(record, actor)


@router.get(
    "/{decision_id}/replay",
    response_model=DecisionReplayResponse,
    summary="Replay a stored decision from its persisted evidence and context",
)
def replay_decision(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
    decision_id: str,
) -> DecisionReplayResponse:
    try:
        result = auth.replay_decision(decision_id=decision_id, actor=actor)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DecisionReplayResponse(**result)


@router.get("/{decision_id}/image", summary="Read the retained note image for a decision")
def decision_image(
    auth: Annotated[AuthenticationService, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
    decision_id: str,
):
    from fastapi import Response

    try:
        data, content_type = auth.get_decision_image(decision_id, actor)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(content=data, media_type=content_type)


@router.post(
    "/{decision_id}/review",
    response_model=DecisionResponse,
    summary="Supervisor review of an escalated decision",
)
def review_decision(
    review: Annotated[ReviewService, Depends(review_service)],
    actor: Annotated[Any, Depends(require_permission("decision:review"))],
    decision_id: str,
    payload: ReviewDecisionRequest,
) -> DecisionResponse:
    try:
        record = review.review(
            decision_id=decision_id,
            reviewer=actor,
            outcome=payload.outcome,
            comment=payload.comment,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _to_response(record, actor)


def _to_response(record: Any, actor=None) -> DecisionResponse:
    from ...infrastructure.security.rbac import Permission, has_permission

    detailed = actor is not None and has_permission(actor.role, Permission.EVIDENCE_READ)
    return DecisionResponse(
        id=record.id,
        session_id=record.session_id,
        device_id=record.device_id,
        operator_id=record.operator_id,
        profile_key=record.profile_key,
        profile_version=record.profile_version,
        result=record.result,
        evidence_score=record.evidence_score,
        policy_version=record.policy_version,
        reasons=(record.reasons or [])
        if detailed
        else [{"code": r.get("code")} for r in (record.reasons or [])],
        evidence=(record.evidence or []) if detailed else [],
        quality=record.quality or {},
        routing=((record.context or {}).get("routing") or {}) if detailed else {},
        evidence_refs=(record.evidence_refs or []) if detailed else [],
        image_sha256=record.image_sha256,
        created_at=record.created_at,
        reviewed_by=record.reviewed_by,
        review_outcome=record.review_outcome,
        review_comment=record.review_comment,
        reviewed_at=record.reviewed_at,
        synced_at=record.synced_at,
    )
