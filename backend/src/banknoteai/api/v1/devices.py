"""Device routes: enrol, list, authenticate, set status."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status

from ..deps import DeviceService, device_service, require_permission
from .schemas import (
    DeviceAuthRequest,
    DeviceEnrolRequest,
    DeviceResponse,
    DeviceStatusRequest,
)

router = APIRouter()


@router.post(
    "/",
    response_model=DeviceResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Enrol a capture device",
)
def enrol_device(
    payload: DeviceEnrolRequest,
    device: Annotated[DeviceService, Depends(device_service)],
    actor: Annotated[Any, Depends(require_permission("device:manage"))] = None,
) -> DeviceResponse:
    try:
        dev, api_key = device.enrol(
            actor=actor,
            name=payload.name,
            serial_number=payload.serial_number,
            model=payload.model,
            location=payload.location,
            channels=payload.channels,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return DeviceResponse(
        id=dev.id,
        name=dev.name,
        serial_number=dev.serial_number,
        model=dev.model,
        location=dev.location,
        channels=dev.channels,
        status=dev.status,
        key_hash=api_key,
        enrolled_by=dev.enrolled_by,
        last_seen_at=dev.last_seen_at,
        created_at=dev.created_at,
    )


@router.get("/", response_model=list[DeviceResponse], summary="List enrolled devices")
def list_devices(
    device: Annotated[DeviceService, Depends(device_service)],
    actor: Annotated[Any, Depends(require_permission("device:read"))] = None,
) -> list[DeviceResponse]:
    items = device.list()
    return [
        DeviceResponse(
            id=d.id,
            name=d.name,
            serial_number=d.serial_number,
            model=d.model,
            location=d.location,
            channels=d.channels,
            status=d.status,
            enrolled_by=d.enrolled_by,
            last_seen_at=d.last_seen_at,
            created_at=d.created_at,
        )
        for d in items
    ]


@router.post("/authenticate", summary="Device authentication (returns device record)")
def authenticate_device(
    payload: DeviceAuthRequest,
    device: Annotated[DeviceService, Depends(device_service)],
) -> dict[str, str]:
    try:
        dev = device.authenticate(device_id=payload.device_id, api_key=payload.api_key)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    return {"device_id": dev.id, "serial_number": dev.serial_number, "status": dev.status}


@router.patch("/{device_id}/status", response_model=DeviceResponse, summary="Change device status")
def set_device_status(
    device_id: str,
    payload: DeviceStatusRequest,
    device: Annotated[DeviceService, Depends(device_service)],
    actor: Annotated[Any, Depends(require_permission("device:manage"))] = None,
) -> DeviceResponse:
    from ...domain.enums import DeviceStatus

    try:
        status_enum = DeviceStatus(payload.status)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"invalid status {payload.status!r}"
        ) from exc
    try:
        dev = device.set_status(actor=actor, device_id=device_id, status=status_enum)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return DeviceResponse(
        id=dev.id,
        name=dev.name,
        serial_number=dev.serial_number,
        model=dev.model,
        location=dev.location,
        channels=dev.channels,
        status=dev.status,
        enrolled_by=dev.enrolled_by,
        last_seen_at=dev.last_seen_at,
        created_at=dev.created_at,
    )
