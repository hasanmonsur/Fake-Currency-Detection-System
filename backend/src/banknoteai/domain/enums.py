"""Enumerations shared by the domain, application and API layers."""

from __future__ import annotations

from enum import StrEnum


class AuthenticationResult(StrEnum):
    """Operator-facing outcome of an authentication attempt.

    The ordering below is also the precedence order used by the decision engine:
    a higher value overrides a lower one (an error is never masked by a PASS).
    """

    PASS = "PASS"
    REVIEW = "REVIEW"
    SUSPECT = "SUSPECT"
    RESCAN = "RESCAN"
    UNSUPPORTED = "UNSUPPORTED"
    DEVICE_ERROR = "DEVICE_ERROR"


#: Ordered by precedence, most severe first (used for aggregation).
RESULT_PRECEDENCE: tuple[AuthenticationResult, ...] = (
    AuthenticationResult.DEVICE_ERROR,
    AuthenticationResult.UNSUPPORTED,
    AuthenticationResult.RESCAN,
    AuthenticationResult.SUSPECT,
    AuthenticationResult.REVIEW,
    AuthenticationResult.PASS,
)


class EvidenceStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"

    @property
    def is_missing(self) -> bool:
        return self in (
            EvidenceStatus.INCONCLUSIVE,
            EvidenceStatus.UNAVAILABLE,
            EvidenceStatus.NOT_APPLICABLE,
        )


class EvidenceKind(StrEnum):
    TEMPLATE_MATCH = "TEMPLATE_MATCH"  # aligned sub-feature vs reference templates
    BLEED_LINES = "BLEED_LINES"  # intaglio bleed-line density
    SERIAL_PANEL = "SERIAL_PANEL"  # serial-number region integrity / OCR
    SERIAL_FORMAT = "SERIAL_FORMAT"  # serial-number checksum/format rule
    CLASSIFIER = "CLASSIFIER"  # denomination / series model
    ANOMALY = "ANOMALY"  # unseen-abnormality model
    AUTHENTICITY = "AUTHENTICITY"  # multi-view genuine/counterfeit model
    UV_RESPONSE = "UV_RESPONSE"
    INFRARED_RESPONSE = "INFRARED_RESPONSE"
    TRANSMITTED_LIGHT = "TRANSMITTED_LIGHT"
    MAGNETIC = "MAGNETIC"
    THICKNESS = "THICKNESS"
    IMAGE_QUALITY = "IMAGE_QUALITY"


class DeviceStatus(StrEnum):
    OK = "OK"
    DEGRADED = "DEGRADED"
    ERROR = "ERROR"
    OFFLINE = "OFFLINE"


class CaptureChannel(StrEnum):
    """Physical acquisition channels a device can provide."""

    RGB_FRONT = "RGB_FRONT"
    RGB_BACK = "RGB_BACK"
    UV = "UV"
    INFRARED = "INFRARED"
    TRANSMITTED = "TRANSMITTED"
    MAGNETIC = "MAGNETIC"
    THICKNESS = "THICKNESS"


class ReasonCode(StrEnum):
    SCREENING_ONLY = "SCREENING_ONLY"
    ALL_MANDATORY_PASSED = "ALL_MANDATORY_PASSED"
    DEVICE_ERROR = "DEVICE_ERROR"
    UNSUPPORTED_CURRENCY = "UNSUPPORTED_CURRENCY"
    INSUFFICIENT_IMAGE_QUALITY = "INSUFFICIENT_IMAGE_QUALITY"
    INCOMPLETE_ACQUISITION = "INCOMPLETE_ACQUISITION"
    MANDATORY_EVIDENCE_MISSING = "MANDATORY_EVIDENCE_MISSING"
    MANDATORY_EVIDENCE_FAILED = "MANDATORY_EVIDENCE_FAILED"
    EVIDENCE_SCORE_BELOW_REVIEW = "EVIDENCE_SCORE_BELOW_REVIEW"
    EVIDENCE_SCORE_IN_REVIEW_BAND = "EVIDENCE_SCORE_IN_REVIEW_BAND"
    SUPPORTING_EVIDENCE_LOW = "SUPPORTING_EVIDENCE_LOW"
    NO_EVIDENCE = "NO_EVIDENCE"


class Severity(StrEnum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ActorRole(StrEnum):
    OPERATOR = "OPERATOR"  # runs captures, sees own decisions
    SUPERVISOR = "SUPERVISOR"  # reviews escalations
    AUDITOR = "AUDITOR"  # read-only full audit + evidence
    ADMIN = "ADMIN"  # registry + users, cannot self-approve
    SERVICE = "SERVICE"  # machine-to-machine (device / sync)
