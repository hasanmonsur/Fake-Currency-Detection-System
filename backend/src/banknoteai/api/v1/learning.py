"""Manual learning + OCR routes (operator-taught training samples)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field

from ...application.learning import LearningService, sample_summary
from ...domain.errors import PolicyViolation
from ..deps import Settings, get_settings, learning_service, require_permission

router = APIRouter()


class OcrLine(BaseModel):
    text: str
    confidence: float
    box: list[list[float]]
    engine: str = ""
    agreement: int = 1
    cluster_size: int = 1
    variants: list[str] = []


class DenominationSuggestion(BaseModel):
    raw: str
    suggested: int
    exact: bool


class OcrResponse(BaseModel):
    text: str
    lines: list[OcrLine]
    engine: str
    serial_candidates: list[str]
    denominations: list[DenominationSuggestion] = []
    detected_currency: str | None = None
    detected_denomination: int | None = None


class LearningExportRequest(BaseModel):
    profile_key: str = Field(min_length=1, max_length=64)


class LearningSampleUpdateRequest(BaseModel):
    profile_key: str = Field(min_length=1, max_length=64)
    authenticity: str = Field(min_length=1, max_length=32)
    side: str = "front"
    physical_note_id: str = ""
    serial: str = ""
    note: str = ""


def _read_bounded(file: UploadFile, settings: Settings) -> bytes:
    data = file.file.read(settings.max_upload_bytes + 1)
    if not data or len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="image exceeds upload limit or is empty")
    return data


@router.post("/ocr/read", response_model=OcrResponse, summary="OCR any scanned/uploaded image")
def read_ocr(
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
    settings: Annotated[Settings, Depends(get_settings)],
    file: UploadFile = File(...),
):
    data = _read_bounded(file, settings)
    try:
        result = learning.read_ocr(data)
    except PolicyViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return OcrResponse(**result)


@router.post(
    "/learning/samples",
    status_code=status.HTTP_201_CREATED,
    summary="Save a manually labelled training sample (OCR is computed and stored as context)",
)
def create_sample(
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
    settings: Annotated[Settings, Depends(get_settings)],
    file: UploadFile = File(...),
    profile_key: str = Form(...),
    authenticity: str = Form(...),
    side: str = Form("front"),
    physical_note_id: str = Form(""),
    serial: str = Form(""),
    note: str = Form(""),
):
    data = _read_bounded(file, settings)
    try:
        sample = learning.create_sample(
            actor=actor,
            image_bytes=data,
            content_type=file.content_type or "",
            profile_key=profile_key,
            authenticity=authenticity,
            side=side,
            physical_note_id=physical_note_id,
            serial=serial,
            note=note,
        )
    except PolicyViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return sample_summary(sample)


@router.get("/learning/samples", summary="List manually taught samples")
def list_samples(
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
    profile_key: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
):
    return [sample_summary(s) for s in learning.list_samples(profile_key=profile_key, limit=limit)]


@router.get("/learning/samples/{sample_id}", summary="Get one teaching sample")
def get_sample(
    sample_id: str,
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        return sample_summary(learning.get_sample(sample_id))
    except PolicyViolation as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/learning/samples/{sample_id}", summary="Correct a teaching sample's label/metadata")
def update_sample(
    sample_id: str,
    payload: LearningSampleUpdateRequest,
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        sample = learning.update_sample(
            actor=actor,
            sample_id=sample_id,
            profile_key=payload.profile_key,
            authenticity=payload.authenticity,
            side=payload.side,
            physical_note_id=payload.physical_note_id,
            serial=payload.serial,
            note=payload.note,
        )
    except PolicyViolation as exc:
        code = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return sample_summary(sample)


@router.delete("/learning/samples/{sample_id}", status_code=204, summary="Delete a teaching sample")
def delete_sample(
    sample_id: str,
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        learning.delete_sample(actor=actor, sample_id=sample_id)
    except PolicyViolation as exc:
        code = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return None


@router.get("/learning/{sample_id}/image", summary="Read a learning sample image")
def sample_image(
    sample_id: str,
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        sample, data = learning.get_sample_with_image(sample_id)
    except PolicyViolation as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=data, media_type=sample.content_type)


@router.post("/learning/export", summary="Export collected samples as a training dataset manifest")
def export_dataset(
    payload: LearningExportRequest,
    learning: Annotated[LearningService, Depends(learning_service)],
    actor: Annotated[Any, Depends(require_permission("decision:create"))],
):
    try:
        return learning.export_dataset(actor=actor, profile_key=payload.profile_key)
    except PolicyViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
