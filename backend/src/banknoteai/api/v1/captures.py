"""Authenticated device capture workflow."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from pydantic import BaseModel

from ...application.acquisition import AcquisitionService, FrameUpload
from ...domain.enums import CaptureChannel
from ..deps import (
    acquisition_service,
    authentication_service,
    device_service,
    require_permission,
)
from .decisions import _to_response
from .schemas import DecisionResponse

router = APIRouter()


class StartCapture(BaseModel):
    device_id: str
    profile_key: str | None = None


class SensorMeasurement(BaseModel):
    """Numeric sensor reading (magnetic/thickness). Image channels use /frames."""

    channel: CaptureChannel
    values: dict[str, float]
    calibration_id: str


@router.post("/", status_code=201)
def start(
    payload: StartCapture,
    acquisition: Annotated[AcquisitionService, Depends(acquisition_service)],
    devices: Annotated[Any, Depends(device_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
    x_device_key: Annotated[str, Header()],
):
    try:
        device = devices.authenticate(payload.device_id, x_device_key)
        capture = acquisition.start_session(
            operator=actor, device=device, profile_key=payload.profile_key
        )
        return {"id": capture.id, "status": capture.status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/frames", status_code=201)
def frame(
    session_id: str,
    channel: CaptureChannel,
    acquisition: Annotated[AcquisitionService, Depends(acquisition_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
    file: UploadFile = File(...),
):
    data = file.file.read(acquisition.max_upload_bytes + 1)
    try:
        row = acquisition.add_frame(
            session_id=session_id,
            operator=actor,
            upload=FrameUpload(channel, data, file.content_type or ""),
        )
        return {"id": row.id, "channel": row.channel, "sha256": row.sha256}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/measurements", status_code=201)
def measurement(
    session_id: str,
    payload: SensorMeasurement,
    acquisition: Annotated[AcquisitionService, Depends(acquisition_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        row = acquisition.add_measurement(
            session_id=session_id,
            operator=actor,
            channel=payload.channel,
            values=payload.values,
            calibration_id=payload.calibration_id,
        )
        return {"id": row.id, "channel": row.channel, "sha256": row.sha256}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/complete")
def complete(
    session_id: str,
    acquisition: Annotated[AcquisitionService, Depends(acquisition_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        row = acquisition.complete(session_id=session_id, operator=actor)
        return {"id": row.id, "status": row.status}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/analyze", response_model=DecisionResponse)
def analyze(
    session_id: str,
    auth: Annotated[Any, Depends(authentication_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        row, _ = auth.analyze_session(session_id=session_id, actor=actor)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Best-effort live push to the capturing agent (offline agent = no-op).
    try:
        if row.device_id:
            from .agent_ws import agent_hub

            agent_hub.publish(
                row.device_id,
                {
                    "type": "decision.result",
                    "session_id": session_id,
                    "decision": {
                        "id": row.id,
                        "result": row.result,
                        "profile_key": row.profile_key,
                        "evidence_score": row.evidence_score,
                    },
                },
            )
    except Exception:  # noqa: BLE001 - push must never fail an analysis
        pass
    return _to_response(row, actor)
