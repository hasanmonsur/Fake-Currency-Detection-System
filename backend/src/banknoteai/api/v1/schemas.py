"""Pydantic request/response schemas for the BankNoteAI API v1."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class LoginResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    access_token: str
    refresh_token: str
    token_type: str
    expires_in: int
    user: dict[str, Any]


class RefreshRequest(BaseModel):
    refresh_token: str


class LogoutRequest(BaseModel):
    refresh_token: str


class UserResponse(BaseModel):
    id: str
    username: str
    role: str
    active: bool
    permissions: list[str] = []
    email: str = ""
    created_at: datetime | None = None
    last_login_at: datetime | None = None
    must_change_password: bool = False


class BootstrapUserRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    email: str
    password: str = Field(min_length=12, max_length=128)
    role: str = "ADMIN"


class AnalyzeUploadRequest(BaseModel):
    profile_key: str
    content_type: str = "image/jpeg"


class DecisionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    session_id: str | None
    device_id: str | None
    operator_id: str | None
    profile_key: str
    profile_version: str
    result: str
    evidence_score: float
    policy_version: str
    reasons: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    quality: dict[str, Any]
    routing: dict[str, Any] = {}
    evidence_refs: list[str]
    image_sha256: str | None
    created_at: datetime
    reviewed_by: str | None = None
    review_outcome: str | None = None
    review_comment: str | None = None
    reviewed_at: datetime | None = None
    synced_at: datetime | None = None


class DecisionListResponse(BaseModel):
    items: list[DecisionResponse]
    limit: int
    offset: int


class DecisionReportResponse(BaseModel):
    generated_at: datetime
    filters: dict[str, Any]
    total: int
    counts_by_result: dict[str, int]
    counts_by_profile: dict[str, int]
    counts_by_device: dict[str, int]
    items: list[DecisionResponse]


class DenominationCountRow(BaseModel):
    denomination: int | None
    count: int
    value: int


class DenominationCountsResponse(BaseModel):
    date: str
    total_notes: int
    total_value: int
    rows: list[DenominationCountRow]


class ReviewDecisionRequest(BaseModel):
    outcome: str
    comment: str = Field(min_length=5)


class DashboardResponse(BaseModel):
    window: str
    counts: dict[str, int]
    pending_sync: int


class DecisionReplayResponse(BaseModel):
    decision_id: str
    stored_result: str
    stored_evidence_score: float
    stored_reason_codes: list[str]
    replayable: bool
    matches: bool | None
    replayed_result: str | None = None
    replayed_evidence_score: float | None = None
    replayed_reason_codes: list[str] = Field(default_factory=list)
    policy_drift: bool = False
    profile_drift: bool = False
    policy_version: str
    profile_key: str
    profile_version: str
    detail: str = ""


class CurrencyProfileResponse(BaseModel):
    schema_version: int = 1
    key: str
    code: str
    denomination: int
    series: str
    profile_version: str
    canonical_size: list[int]
    required_channels: list[str]
    template_bundle: str
    enabled: bool
    notes: str
    policy: dict[str, Any]
    features: list[dict[str, Any]]


class ProposeProfileRequest(BaseModel):
    schema_version: int = 1
    model_config = ConfigDict(extra="allow")
    code: str
    denomination: int
    series: str
    profile_version: str
    template_bundle: str
    canonical_size: list[int]
    required_channels: list[str]
    enabled: bool
    notes: str
    policy: dict[str, Any]
    features: list[dict[str, Any]]


class ApprovalRequestResponse(BaseModel):
    id: str
    kind: str
    resource_type: str
    resource_id: str | None
    status: str
    maker_id: str
    checker_id: str | None
    comment: str | None
    payload: dict[str, Any] = {}
    decided_at: datetime | None
    created_at: datetime


class ApprovalDecideRequest(BaseModel):
    approve: bool
    comment: str | None = None


class ApprovalUpdateRequest(BaseModel):
    payload: dict[str, Any]


class ActivationCheckItem(BaseModel):
    name: str
    ok: bool
    detail: str


class ActivationCheckResponse(BaseModel):
    model_id: str
    eligible: bool
    checks: list[ActivationCheckItem]


class ModelVersionResponse(BaseModel):
    id: str
    name: str
    version: str
    kind: str
    sha256: str
    signing_key_id: str
    storage_key: str
    manifest: dict[str, Any]
    metrics: dict[str, Any]
    status: str
    activated_at: datetime | None
    activated_by: str | None
    created_at: datetime


class ModelRegisterRequest(BaseModel):
    name: str
    version: str
    kind: str = "classifier"
    artifact_sha256: str | None = None
    metrics: dict[str, Any] = {}


class AuditEventResponse(BaseModel):
    seq: int
    actor: str
    actor_role: str
    action: str
    resource_type: str
    resource_id: str | None
    payload: dict[str, Any]
    prev_hash: str
    event_hash: str
    occurred_at: datetime


class AuditVerifyResponse(BaseModel):
    ok: bool
    events: int
    broken_at: int
    head_hash: str | None


class DeviceResponse(BaseModel):
    id: str
    name: str
    serial_number: str
    model: str
    location: str
    channels: list[str]
    status: str
    key_hash: str | None = None
    enrolled_by: str | None = None
    last_seen_at: datetime | None = None
    created_at: datetime


class DeviceEnrolRequest(BaseModel):
    name: str
    serial_number: str
    model: str = "generic"
    location: str = ""
    channels: list[str] = ["RGB_FRONT"]


class DeviceAuthRequest(BaseModel):
    device_id: str
    api_key: str


class DeviceStatusRequest(BaseModel):
    status: str


class SyncResponse(BaseModel):
    published: int
    failed: int


class DeadLetterMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    aggregate_type: str
    aggregate_id: str
    idempotency_key: str
    status: str
    attempts: int
    last_error: str | None
    created_at: datetime


class DeadLetterListResponse(BaseModel):
    items: list[DeadLetterMessageResponse]
    limit: int


class ProfileListItem(BaseModel):
    key: str
    code: str
    denomination: int
    series: str
    profile_version: str
    enabled: bool
