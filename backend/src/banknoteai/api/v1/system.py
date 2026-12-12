"""Background cron job status + manual trigger (authenticated)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ...application.alerts import AlertService
from ...application.auto_ingest import reset_analysis_data
from ...application.cron import persist_job_state
from ...domain.errors import PolicyViolation
from ...infrastructure.db.uow import SqlUnitOfWork
from ...infrastructure.security.crypto import AesGcmCipher
from ...infrastructure.storage.evidence import EncryptedEvidenceStore
from ..deps import get_settings, require_permission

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
    settings: Annotated[Any, Depends(get_settings)],
):
    if payload.confirm != "RESET":
        raise HTTPException(
            status_code=400, detail='confirmation required: send {"confirm": "RESET"}'
        )
    factory = request.app.state.session_factory
    store = EncryptedEvidenceStore(
        settings.evidence_dir, AesGcmCipher(settings.evidence_encryption_key)
    )
    return reset_analysis_data(lambda: SqlUnitOfWork(factory), actor, evidence_store=store)


class ToggleJobRequest(BaseModel):
    enabled: bool


@router.patch(
    "/jobs/{name}/enabled", summary="Turn a background cron job on or off (persisted, audited)"
)
def toggle_job(
    name: str,
    payload: ToggleJobRequest,
    request: Request,
    actor: Annotated[Any, Depends(require_permission("user:manage"))],
):
    scheduler = getattr(request.app.state, "cron_scheduler", None)
    if scheduler is None:
        raise HTTPException(status_code=503, detail="background scheduler is not running")
    job = scheduler.jobs.get(name)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown cron job: {name}")
    job.enabled = payload.enabled
    factory = request.app.state.session_factory
    persist_job_state(
        lambda: SqlUnitOfWork(factory), name=name, enabled=payload.enabled, actor=actor
    )
    return job.status()


class AlertRuleRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    device_id: str | None = None
    branch: str | None = None
    results: list[str] = []
    emails: list[str] = Field(min_length=1)


class AlertRuleEnabledRequest(BaseModel):
    enabled: bool


def _alerts(request: Request, settings: Any) -> AlertService:
    factory = request.app.state.session_factory
    return AlertService(lambda: SqlUnitOfWork(factory), settings)


def _rule_view(rule: Any) -> dict[str, Any]:
    return {
        "id": rule.id,
        "name": rule.name,
        "device_id": rule.device_id,
        "branch": rule.branch,
        "results": list(rule.results or []),
        "emails": list(rule.emails or []),
        "enabled": bool(rule.enabled),
        "created_at": rule.created_at.isoformat() if getattr(rule, "created_at", None) else None,
    }


@router.get("/alerts", summary="List email alert rules + SMTP status")
def list_alerts(
    request: Request,
    actor: Annotated[Any, Depends(require_permission("user:manage"))],
    settings: Annotated[Any, Depends(get_settings)],
):
    service = _alerts(request, settings)
    return {
        "smtp_configured": service.smtp_configured,
        "smtp_from": settings.smtp_from,
        "rules": [_rule_view(rule) for rule in service.list_rules()],
    }


@router.post("/alerts", status_code=201, summary="Create an email alert rule (per device/branch)")
def create_alert(
    payload: AlertRuleRequest,
    request: Request,
    actor: Annotated[Any, Depends(require_permission("user:manage"))],
    settings: Annotated[Any, Depends(get_settings)],
):
    try:
        rule = _alerts(request, settings).create_rule(
            actor=actor,
            name=payload.name,
            device_id=payload.device_id,
            branch=payload.branch,
            results=payload.results,
            emails=payload.emails,
        )
    except PolicyViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _rule_view(rule)


@router.patch("/alerts/{rule_id}/enabled", summary="Enable or disable an email alert rule")
def toggle_alert(
    rule_id: str,
    payload: AlertRuleEnabledRequest,
    request: Request,
    actor: Annotated[Any, Depends(require_permission("user:manage"))],
    settings: Annotated[Any, Depends(get_settings)],
):
    try:
        rule = _alerts(request, settings).set_rule_enabled(
            rule_id=rule_id, enabled=payload.enabled, actor=actor
        )
    except PolicyViolation as exc:
        code = 404 if "unknown" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return _rule_view(rule)


@router.delete("/alerts/{rule_id}", status_code=204, summary="Delete an email alert rule")
def delete_alert(
    rule_id: str,
    request: Request,
    actor: Annotated[Any, Depends(require_permission("user:manage"))],
    settings: Annotated[Any, Depends(get_settings)],
):
    try:
        _alerts(request, settings).delete_rule(rule_id=rule_id, actor=actor)
    except PolicyViolation as exc:
        code = 404 if "unknown" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return None
