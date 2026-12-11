"""The evidence-based authentication decision engine.

Design contract (checked by the unit tests):

* ``PASS`` requires *every* mandatory feature to report ``PASS`` with sufficient
  confidence **and** the weighted evidence score to reach ``pass_threshold``.
* Missing / inconclusive mandatory evidence can never produce ``PASS``. It maps
  to ``REVIEW`` (default) or ``RESCAN`` depending on policy.
* Any mandatory ``FAIL`` escalates to ``SUSPECT``.
* Device failure, unsupported design, bad image quality and incomplete capture
  are hard gates and are evaluated before any evidence.
* The engine never performs I/O and never mutates its inputs, so a decision is
  reproducible from the stored evidence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from .enums import (
    AuthenticationResult,
    DeviceStatus,
    EvidenceStatus,
    ReasonCode,
    Severity,
)
from .models import (
    STATUS_VALUE,
    Decision,
    DecisionRequest,
    Evidence,
    Reason,
)

#: Evidence statuses that are treated as "missing" for mandatory gating.
_MISSING = {
    EvidenceStatus.INCONCLUSIVE,
    EvidenceStatus.UNAVAILABLE,
    EvidenceStatus.NOT_APPLICABLE,
}


def _weighted_score(
    evidence: Iterable[Evidence],
    weights: Mapping[str, float],
    *,
    default_weight: float = 1.0,
) -> float:
    total = 0.0
    denominator = 0.0
    for item in evidence:
        if item.status is EvidenceStatus.NOT_APPLICABLE:
            continue
        weight = float(weights.get(item.feature_id, default_weight))
        if weight <= 0:
            continue
        total += weight * STATUS_VALUE[item.status]
        denominator += weight
    if denominator == 0.0:
        return 0.0
    return total / denominator


def _dedupe(ids: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ids))


class DecisionEngine:
    """Deterministic, side-effect free decision engine."""

    def evaluate(self, request: DecisionRequest) -> Decision:
        ctx = request.context
        policy = request.policy
        evidence = tuple(request.evidence)
        if len({e.feature_id for e in evidence}) != len(evidence):
            raise ValueError("duplicate evidence feature IDs are not permitted")
        mandatory_ids = _dedupe(request.mandatory_feature_ids)

        by_id: dict[str, Evidence] = {e.feature_id: e for e in evidence}
        score = round(_weighted_score(evidence, request.weights), 6)

        # ---- Hard gates -------------------------------------------------
        if ctx.device_status in (DeviceStatus.ERROR, DeviceStatus.OFFLINE):
            return self._result(
                AuthenticationResult.DEVICE_ERROR,
                score,
                [
                    Reason(
                        ReasonCode.DEVICE_ERROR,
                        ctx.device_message or "capture device reported an error",
                        Severity.HIGH,
                    )
                ],
                evidence,
                policy,
                request.profile_key,
            )

        if not ctx.currency_supported:
            return self._result(
                AuthenticationResult.UNSUPPORTED,
                score,
                [
                    Reason(
                        ReasonCode.UNSUPPORTED_CURRENCY,
                        ctx.unsupported_reason
                        or "currency design is not present in the approved registry",
                        Severity.MEDIUM,
                    )
                ],
                evidence,
                policy,
                request.profile_key,
            )

        if not ctx.image_quality_ok:
            detail = ctx.image_quality_detail or "image quality below acquisition threshold"
            return self._result(
                AuthenticationResult.RESCAN,
                score,
                [
                    Reason(
                        ReasonCode.INSUFFICIENT_IMAGE_QUALITY,
                        detail,
                        Severity.MEDIUM,
                    )
                ],
                evidence,
                policy,
                request.profile_key,
            )

        if not ctx.acquisition_complete:
            channels = ", ".join(sorted(str(c) for c in ctx.missing_channels)) or "unknown"
            return self._result(
                AuthenticationResult.RESCAN,
                score,
                [
                    Reason(
                        ReasonCode.INCOMPLETE_ACQUISITION,
                        f"missing required capture channel(s): {channels}",
                        Severity.MEDIUM,
                    )
                ],
                evidence,
                policy,
                request.profile_key,
            )

        if not mandatory_ids:
            # No mandatory evidence configured -> cannot authenticate, only escalate.
            return self._result(
                AuthenticationResult.REVIEW,
                score,
                [
                    Reason(
                        ReasonCode.NO_EVIDENCE,
                        "currency profile declares no mandatory evidence; manual review required",
                        Severity.HIGH,
                    )
                ],
                evidence,
                policy,
                request.profile_key,
            )

        # ---- Evidence evaluation ---------------------------------------
        missing: list[str] = []
        failed: list[str] = []
        low_confidence: list[str] = []
        for feature_id in mandatory_ids:
            item = by_id.get(feature_id)
            if item is None:
                missing.append(feature_id)
                continue
            if request.minimum_confidence > 0 and (
                item.confidence is None or item.confidence < request.minimum_confidence
            ):
                low_confidence.append(feature_id)
                missing.append(feature_id)
                continue
            if item.status in _MISSING:
                missing.append(feature_id)
            elif item.status is EvidenceStatus.FAIL:
                failed.append(feature_id)

        reasons: list[Reason] = []

        if failed:
            reasons.append(
                Reason(
                    ReasonCode.MANDATORY_EVIDENCE_FAILED,
                    "mandatory security feature(s) failed verification: " + ", ".join(failed),
                    Severity.HIGH,
                    tuple(failed),
                )
            )
            if policy.fail_fast_on_mandatory_failure:
                return self._result(
                    AuthenticationResult.SUSPECT,
                    score,
                    reasons,
                    evidence,
                    policy,
                    request.profile_key,
                )

        if missing:
            reasons.append(
                Reason(
                    ReasonCode.MANDATORY_EVIDENCE_MISSING,
                    "mandatory evidence unavailable or inconclusive: " + ", ".join(missing),
                    Severity.HIGH,
                    _dedupe(missing),
                )
            )
            if low_confidence:
                reasons.append(
                    Reason(
                        ReasonCode.MANDATORY_EVIDENCE_MISSING,
                        "evidence rejected for low confidence: " + ", ".join(low_confidence),
                        Severity.MEDIUM,
                        _dedupe(low_confidence),
                    )
                )
            return self._result(
                policy.missing_evidence_outcome,
                score,
                reasons,
                evidence,
                policy,
                request.profile_key,
            )

        if failed:  # pragma: no cover - only reachable if fail_fast is disabled
            return self._result(
                AuthenticationResult.SUSPECT,
                score,
                reasons,
                evidence,
                policy,
                request.profile_key,
            )

        if score < policy.review_threshold:
            reasons.append(
                Reason(
                    ReasonCode.EVIDENCE_SCORE_BELOW_REVIEW,
                    f"weighted evidence score {score:.3f} is below the review floor "
                    f"{policy.review_threshold:.3f}",
                    Severity.HIGH,
                )
            )
            return self._result(
                AuthenticationResult.SUSPECT,
                score,
                reasons,
                evidence,
                policy,
                request.profile_key,
            )

        if score < policy.pass_threshold:
            reasons.append(
                Reason(
                    ReasonCode.EVIDENCE_SCORE_IN_REVIEW_BAND,
                    f"weighted evidence score {score:.3f} is inside the review band "
                    f"[{policy.review_threshold:.3f}, {policy.pass_threshold:.3f})",
                    Severity.MEDIUM,
                )
            )
            return self._result(
                AuthenticationResult.REVIEW,
                score,
                reasons,
                evidence,
                policy,
                request.profile_key,
            )

        if not ctx.authentication_authorized:
            return self._result(
                AuthenticationResult.REVIEW,
                score,
                [
                    Reason(
                        ReasonCode.SCREENING_ONLY,
                        "Experimental screening only; commercial authentication has not been qualified",
                        Severity.HIGH,
                    )
                ],
                evidence,
                policy,
                request.profile_key,
            )

        reasons.append(
            Reason(
                ReasonCode.ALL_MANDATORY_PASSED,
                f"all mandatory security features passed with a weighted score of {score:.3f}",
                Severity.INFO,
                mandatory_ids,
            )
        )
        return self._result(
            AuthenticationResult.PASS,
            score,
            reasons,
            evidence,
            policy,
            request.profile_key,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _result(
        result: AuthenticationResult,
        score: float,
        reasons: Sequence[Reason],
        evidence: tuple[Evidence, ...],
        policy,
        profile_key: str | None,
    ) -> Decision:
        # Never allow a PASS to leak through without an explicit PASS reason.
        if result is AuthenticationResult.PASS:
            assert any(r.code is ReasonCode.ALL_MANDATORY_PASSED for r in reasons)
        return Decision(
            result=result,
            evidence_score=score,
            reasons=tuple(reasons),
            evidence=evidence,
            policy_version=policy.policy_version,
            profile_key=profile_key,
        )


def summarize_evidence(decisions: Sequence[Decision]) -> dict[str, int]:
    """Small helper used by dashboards and tests."""
    counts: dict[str, int] = {}
    for decision in decisions:
        counts[str(decision.result)] = counts.get(str(decision.result), 0) + 1
    return counts


def downgrade_for_review(decision: Decision, reason: Reason) -> Decision:
    """Utility used when a supervisor rejects an auto-PASS."""
    return replace(
        decision,
        result=AuthenticationResult.REVIEW,
        reasons=decision.reasons + (reason,),
    )
