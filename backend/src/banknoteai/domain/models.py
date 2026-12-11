"""Domain models for the currency registry, evidence and decisions.

Everything here is framework-free and serialisable so that it can be unit tested
without a database or a camera.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .enums import (
    AuthenticationResult,
    CaptureChannel,
    DeviceStatus,
    EvidenceKind,
    EvidenceStatus,
    ReasonCode,
    Severity,
)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Canonical processing frame used by the reference image-processing pipeline.
CANONICAL_WIDTH = 1167
CANONICAL_HEIGHT = 519


@dataclass(frozen=True, slots=True)
class Region:
    """Pixel rectangle in the canonical frame (inclusive-exclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        if min(self.x0, self.y0) < 0:
            raise ValueError(f"negative region origin: {self}")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"empty region: {self}")

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_dict(self) -> dict[str, int]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}

    def crop(self, image: Any) -> Any:
        """Crop a numpy HxWxC image. Imported lazily to keep the domain pure."""
        return image[self.y0 : self.y1, self.x0 : self.x1]


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """A verifiable security feature declared by a currency profile."""

    id: str
    label: str
    kind: EvidenceKind
    region: Region | None = None
    mandatory: bool = True
    weight: float = 1.0
    channel: CaptureChannel = CaptureChannel.RGB_FRONT
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"feature {self.id}: weight must be positive")
        if self.mandatory and self.kind == EvidenceKind.IMAGE_QUALITY:
            raise ValueError("image quality is a gate, not an evidence feature")

    @property
    def is_mandatory(self) -> bool:
        return self.mandatory

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": str(self.kind),
            "region": self.region.as_dict() if self.region else None,
            "mandatory": self.mandatory,
            "weight": self.weight,
            "channel": str(self.channel),
            "params": dict(self.params),
        }


@dataclass(frozen=True, slots=True)
class DecisionPolicy:
    """Tunable thresholds for the evidence-based decision engine."""

    policy_version: str = "1.0"
    pass_threshold: float = 0.80
    review_threshold: float = 0.55
    missing_evidence_outcome: AuthenticationResult = AuthenticationResult.REVIEW
    #: A single mandatory failure is enough to escalate to SUSPECT.
    fail_fast_on_mandatory_failure: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.review_threshold <= self.pass_threshold <= 1.0:
            raise ValueError("require 0 <= review_threshold <= pass_threshold <= 1")
        if self.missing_evidence_outcome not in (
            AuthenticationResult.REVIEW,
            AuthenticationResult.RESCAN,
        ):
            raise ValueError("missing evidence may only map to REVIEW or RESCAN")


@dataclass(frozen=True, slots=True)
class CurrencyProfile:
    """A supported currency / denomination / design series."""

    code: str  # ISO-4217, e.g. "INR"
    denomination: int  # face value, e.g. 500
    series: str  # design series, e.g. "2016"
    profile_version: str
    canonical_size: tuple[int, int] = (CANONICAL_WIDTH, CANONICAL_HEIGHT)
    required_channels: tuple[CaptureChannel, ...] = (CaptureChannel.RGB_FRONT,)
    features: tuple[FeatureSpec, ...] = ()
    template_bundle: str = ""
    policy: DecisionPolicy = field(default_factory=DecisionPolicy)
    enabled: bool = True
    notes: str = ""

    @property
    def key(self) -> str:
        return f"{self.code}:{self.denomination}:{self.series}"

    @property
    def mandatory_features(self) -> tuple[FeatureSpec, ...]:
        return tuple(f for f in self.features if f.mandatory)

    @property
    def weights(self) -> dict[str, float]:
        return {f.id: f.weight for f in self.features}

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "schema_version": 1,
            "code": self.code,
            "denomination": self.denomination,
            "series": self.series,
            "profile_version": self.profile_version,
            "canonical_size": list(self.canonical_size),
            "required_channels": [str(c) for c in self.required_channels],
            "template_bundle": self.template_bundle,
            "enabled": self.enabled,
            "notes": self.notes,
            "policy": {
                "policy_version": self.policy.policy_version,
                "pass_threshold": self.policy.pass_threshold,
                "review_threshold": self.policy.review_threshold,
                "missing_evidence_outcome": str(self.policy.missing_evidence_outcome),
                "fail_fast_on_mandatory_failure": self.policy.fail_fast_on_mandatory_failure,
            },
            "features": [f.to_dict() for f in self.features],
        }


# ---------------------------------------------------------------------------
# Evidence and decisions
# ---------------------------------------------------------------------------

#: Contribution of each evidence status to the weighted evidence score.
STATUS_VALUE: Mapping[EvidenceStatus, float] = {
    EvidenceStatus.PASS: 1.0,
    EvidenceStatus.FAIL: 0.0,
    EvidenceStatus.INCONCLUSIVE: 0.35,
    EvidenceStatus.UNAVAILABLE: 0.35,
    EvidenceStatus.NOT_APPLICABLE: 0.0,
}


@dataclass(frozen=True, slots=True)
class Evidence:
    """A single, independently produced verification result.

    Evidence is produced by a *verifier* (vision module, ML model, sensor driver)
    and is never invented by the decision engine. ``status`` must reflect what
    was actually measured: a missing model yields ``UNAVAILABLE``, never ``PASS``.
    """

    feature_id: str
    kind: EvidenceKind
    status: EvidenceStatus
    label: str = ""
    score: float | None = None
    confidence: float | None = None
    detail: str = ""
    metrics: Mapping[str, Any] = field(default_factory=dict)
    evidence_ref: str | None = None
    duration_ms: int | None = None

    def __post_init__(self) -> None:
        if not self.feature_id:
            raise ValueError("evidence.feature_id is required")
        if self.score is not None and not 0.0 <= self.score <= 1.0:
            raise ValueError(f"{self.feature_id}: score must be within [0, 1]")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"{self.feature_id}: confidence must be within [0, 1]")

    @property
    def is_missing(self) -> bool:
        return self.status.is_missing

    @property
    def value(self) -> float:
        return STATUS_VALUE[self.status]

    def with_status(self, status: EvidenceStatus, detail: str | None = None) -> Evidence:
        return replace(self, status=status, detail=detail if detail is not None else self.detail)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "kind": str(self.kind),
            "status": str(self.status),
            "label": self.label,
            "score": self.score,
            "confidence": self.confidence,
            "detail": self.detail,
            "metrics": dict(self.metrics),
            "evidence_ref": self.evidence_ref,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Evidence":
        """Rebuild from :meth:`to_dict` (decision replay); invalid values raise."""
        return cls(
            feature_id=str(data["feature_id"]),
            kind=EvidenceKind(str(data["kind"])),
            status=EvidenceStatus(str(data["status"])),
            label=str(data.get("label", "")),
            score=float(data["score"]) if data.get("score") is not None else None,
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            detail=str(data.get("detail", "")),
            metrics=dict(data.get("metrics") or {}),
            evidence_ref=data.get("evidence_ref"),
            duration_ms=int(data["duration_ms"]) if data.get("duration_ms") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class Reason:
    code: ReasonCode
    message: str
    severity: Severity
    feature_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": str(self.code),
            "message": self.message,
            "severity": str(self.severity),
            "feature_ids": list(self.feature_ids),
        }


@dataclass(frozen=True, slots=True)
class DecisionContext:
    """Non-evidence facts that gate the decision."""

    device_status: DeviceStatus = DeviceStatus.OK
    device_message: str = ""
    currency_supported: bool = True
    unsupported_reason: str = ""
    image_quality_ok: bool = True
    image_quality_score: float | None = None
    image_quality_detail: str = ""
    acquisition_complete: bool = True
    missing_channels: tuple[CaptureChannel, ...] = ()
    authentication_authorized: bool = True
    # OCR profile-routing evidence for auto-ingested notes (detected
    # currency/denomination + basis); empty for manual analyses. Replay and
    # the decision engine ignore it — it exists for operator transparency.
    routing: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON snapshot persisted with every decision for exact replay."""
        return {
            "device_status": str(self.device_status),
            "device_message": self.device_message,
            "currency_supported": self.currency_supported,
            "unsupported_reason": self.unsupported_reason,
            "image_quality_ok": self.image_quality_ok,
            "image_quality_score": self.image_quality_score,
            "image_quality_detail": self.image_quality_detail,
            "acquisition_complete": self.acquisition_complete,
            "missing_channels": [str(c) for c in self.missing_channels],
            "authentication_authorized": self.authentication_authorized,
            "routing": dict(self.routing),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecisionContext":
        """Rebuild from :meth:`to_dict`; unknown keys are ignored, bad enum values raise."""
        return cls(
            device_status=DeviceStatus(str(data.get("device_status", DeviceStatus.OFFLINE))),
            device_message=str(data.get("device_message", "")),
            currency_supported=bool(data.get("currency_supported", True)),
            unsupported_reason=str(data.get("unsupported_reason", "")),
            image_quality_ok=bool(data.get("image_quality_ok", True)),
            image_quality_score=(
                float(data["image_quality_score"])
                if data.get("image_quality_score") is not None
                else None
            ),
            image_quality_detail=str(data.get("image_quality_detail", "")),
            acquisition_complete=bool(data.get("acquisition_complete", True)),
            missing_channels=tuple(
                CaptureChannel(str(c)) for c in data.get("missing_channels", ())
            ),
            authentication_authorized=bool(data.get("authentication_authorized", True)),
            routing=dict(data.get("routing") or {}),
        )


@dataclass(frozen=True, slots=True)
class Decision:
    result: AuthenticationResult
    evidence_score: float
    reasons: tuple[Reason, ...]
    evidence: tuple[Evidence, ...]
    policy_version: str
    profile_key: str | None = None

    @property
    def passed(self) -> bool:
        return self.result is AuthenticationResult.PASS

    @property
    def requires_human_review(self) -> bool:
        return self.result in (
            AuthenticationResult.REVIEW,
            AuthenticationResult.SUSPECT,
        )

    def reason_codes(self) -> tuple[ReasonCode, ...]:
        return tuple(r.code for r in self.reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "result": str(self.result),
            "evidence_score": round(self.evidence_score, 6),
            "policy_version": self.policy_version,
            "profile_key": self.profile_key,
            "reasons": [r.to_dict() for r in self.reasons],
            "evidence": [e.to_dict() for e in self.evidence],
        }


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """Input bundle for :class:`DecisionEngine`."""

    context: DecisionContext
    evidence: Sequence[Evidence]
    mandatory_feature_ids: Sequence[str]
    weights: Mapping[str, float] = field(default_factory=dict)
    policy: DecisionPolicy = field(default_factory=DecisionPolicy)
    profile_key: str | None = None
    #: Minimum confidence an evidence item needs before it may count as PASS/FAIL.
    minimum_confidence: float = 0.0
