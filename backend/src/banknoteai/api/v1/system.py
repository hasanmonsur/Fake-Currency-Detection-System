"""Background cron job status + manual trigger (authenticated)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ...application.auto_ingest import reset_analysis_data
from ...infrastructure.db.uow import SqlUnitOfWork
from ..deps import require_permission

router = APIRouter()


class ResetAnalysisRequest(BaseModel):
    confirm: str = Field(min_length=1, max_length=32)


@router.get("/jobs", summary="List background cron jobs and their last runs")
def list_jobs(
    request: Request,
    actor: Annotated[Any, Depends(require_permission("decision:read"))],
):
    scheduler = getattr(request.app.state, "cron_scheduler", None)
    if scheduler is None:
        return []
    return scheduler.status()


@router.post("/jobs/{name}/run", summary="Run a background job immediately")
def run_job(
    name: str,
    request: Request,
    actor: Annotated[Any, Depends(require_permission("sync:run"))],
):
    scheduler = getattr(request.app.state, "cron_scheduler", None)
    if scheduler is None:
        raise HTTPException(status_code=503, detail="background scheduler is not running")
    try:
        return scheduler.run_now(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/reset-analysis", summary="Clear all analysis data for a fresh retake (admin, audited)"
)
def reset_analysis(
    payload: ResetAnalysisRequest,
    request: Request,
    actor: Annotated[Any, Depends(require_permission("user:manage"))],
):
    if payload.confirm != "RESET":
        raise HTTPException(
            status_code=400, detail='confirmation required: send {"confirm": "RESET"}'
        )
    factory = request.app.state.session_factory
    return reset_analysis_data(lambda: SqlUnitOfWork(factory), actor)
