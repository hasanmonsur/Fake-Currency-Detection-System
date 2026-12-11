"""Review routes: supervisor disposition of escalated decisions."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status

from ..deps import ReviewService, require_permission, review_service
from .schemas import DecisionResponse, ReviewDecisionRequest

router = APIRouter()


@router.post(
    "/{decision_id}",
    response_model=DecisionResponse,
    summary="Review/escalate a decision (supervisor only)",
)
def review_decision(
    decision_id: str,
    payload: ReviewDecisionRequest,
    review: Annotated[ReviewService, Depends(review_service)],
    actor: Annotated[Any, Depends(require_permission("decision:review"))] = None,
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
        reasons=record.reasons or [],
        evidence=record.evidence or [],
        quality=record.quality or {},
        evidence_refs=record.evidence_refs or [],
        image_sha256=record.image_sha256,
        created_at=record.created_at,
        reviewed_by=record.reviewed_by,
        review_outcome=record.review_outcome,
        review_comment=record.review_comment,
        reviewed_at=record.reviewed_at,
        synced_at=record.synced_at,
    )
