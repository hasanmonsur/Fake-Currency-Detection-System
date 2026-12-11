from __future__ import annotations

import pytest

from banknoteai.domain.decision import DecisionEngine
from banknoteai.domain.enums import (
    AuthenticationResult,
    CaptureChannel,
    DeviceStatus,
    EvidenceKind,
    EvidenceStatus,
    ReasonCode,
)
from banknoteai.domain.models import (
    DecisionContext,
    DecisionPolicy,
    DecisionRequest,
    Evidence,
)

MANDATORY = ("f1", "f2", "serial")


def ev(fid: str, status: EvidenceStatus, *, conf: float = 0.95, score: float = 0.9) -> Evidence:
    kind = EvidenceKind.SERIAL_PANEL if fid == "serial" else EvidenceKind.TEMPLATE_MATCH
    return Evidence(fid, kind, status, score=score, confidence=conf)


def request(
    evidence: list[Evidence],
    *,
    ctx: DecisionContext | None = None,
    policy: DecisionPolicy | None = None,
) -> DecisionRequest:
    return DecisionRequest(
        context=ctx or DecisionContext(),
        evidence=evidence,
        mandatory_feature_ids=MANDATORY,
        weights={"f1": 2.0, "f2": 1.0, "serial": 2.0},
        policy=policy or DecisionPolicy(pass_threshold=0.8, review_threshold=0.55),
        profile_key="BDT:500:2023",
        minimum_confidence=0.5,
    )


engine = DecisionEngine()


def test_duplicate_evidence_cannot_override_a_failure():
    with pytest.raises(ValueError, match="duplicate"):
        engine.evaluate(
            request(
                [
                    ev("f1", EvidenceStatus.FAIL),
                    ev("f1", EvidenceStatus.PASS),
                    ev("f2", EvidenceStatus.PASS),
                    ev("serial", EvidenceStatus.PASS),
                ]
            )
        )


def test_unknown_mandatory_confidence_cannot_pass():
    evidence = [
        ev("f1", EvidenceStatus.PASS),
        ev("f2", EvidenceStatus.PASS),
        Evidence("serial", EvidenceKind.SERIAL_PANEL, EvidenceStatus.PASS, confidence=None),
    ]
    assert engine.evaluate(request(evidence)).result is AuthenticationResult.REVIEW


def test_all_mandatory_pass_yields_pass():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", EvidenceStatus.PASS),
            ]
        )
    )
    assert decision.result is AuthenticationResult.PASS
    assert decision.passed is True
    assert decision.evidence_score == 1.0
    assert ReasonCode.ALL_MANDATORY_PASSED in decision.reason_codes()


@pytest.mark.parametrize(
    "status",
    [EvidenceStatus.UNAVAILABLE, EvidenceStatus.INCONCLUSIVE, EvidenceStatus.NOT_APPLICABLE],
)
def test_missing_mandatory_never_passes(status):
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", status),
            ]
        )
    )
    assert decision.result is AuthenticationResult.REVIEW
    assert decision.passed is False
    assert ReasonCode.MANDATORY_EVIDENCE_MISSING in decision.reason_codes()


def test_missing_evidence_can_map_to_rescan_by_policy():
    policy = DecisionPolicy(
        pass_threshold=0.8,
        review_threshold=0.55,
        missing_evidence_outcome=AuthenticationResult.RESCAN,
    )
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", EvidenceStatus.UNAVAILABLE),
            ],
            policy=policy,
        )
    )
    assert decision.result is AuthenticationResult.RESCAN


def test_mandatory_failure_escalates_to_suspect():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.FAIL),
                ev("serial", EvidenceStatus.PASS),
            ]
        )
    )
    assert decision.result is AuthenticationResult.SUSPECT
    assert ReasonCode.MANDATORY_EVIDENCE_FAILED in decision.reason_codes()
    assert "f2" in decision.reasons[0].feature_ids


def test_failure_wins_over_missing_evidence():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.FAIL),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", EvidenceStatus.UNAVAILABLE),
            ]
        )
    )
    assert decision.result is AuthenticationResult.SUSPECT


def test_absent_evidence_item_is_missing_not_pass():
    decision = engine.evaluate(
        request([ev("f1", EvidenceStatus.PASS), ev("f2", EvidenceStatus.PASS)])
    )
    assert decision.result is AuthenticationResult.REVIEW
    assert "serial" in decision.reasons[0].feature_ids


def test_low_confidence_evidence_is_treated_as_missing():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", EvidenceStatus.PASS, conf=0.2),
            ]
        )
    )
    assert decision.result is AuthenticationResult.REVIEW
    assert decision.passed is False


def test_missing_and_low_confidence_produce_two_reasons():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS, conf=0.1),
                ev("serial", EvidenceStatus.UNAVAILABLE),
            ]
        )
    )
    codes = [r.code for r in decision.reasons]
    assert codes.count(ReasonCode.MANDATORY_EVIDENCE_MISSING) == 2


def test_device_error_takes_precedence_over_pass_evidence():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", EvidenceStatus.PASS),
            ],
            ctx=DecisionContext(device_status=DeviceStatus.ERROR, device_message="lamp failure"),
        )
    )
    assert decision.result is AuthenticationResult.DEVICE_ERROR
    assert decision.reasons[0].message == "lamp failure"


def test_unsupported_currency_returns_unsupported():
    decision = engine.evaluate(
        request(
            [],
            ctx=DecisionContext(currency_supported=False, unsupported_reason="INR 200 series 2023"),
        )
    )
    assert decision.result is AuthenticationResult.UNSUPPORTED


def test_bad_quality_returns_rescan():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", EvidenceStatus.PASS),
            ],
            ctx=DecisionContext(image_quality_ok=False, image_quality_detail="blur=14.2"),
        )
    )
    assert decision.result is AuthenticationResult.RESCAN
    assert decision.reasons[0].code is ReasonCode.INSUFFICIENT_IMAGE_QUALITY


def test_incomplete_acquisition_returns_rescan_with_channels():
    decision = engine.evaluate(
        request(
            [
                ev("f1", EvidenceStatus.PASS),
                ev("f2", EvidenceStatus.PASS),
                ev("serial", EvidenceStatus.PASS),
            ],
            ctx=DecisionContext(acquisition_complete=False, missing_channels=(CaptureChannel.UV,)),
        )
    )
    assert decision.result is AuthenticationResult.RESCAN
    assert "UV" in decision.reasons[0].message


def test_score_inside_review_band_returns_review():
    # Every mandatory passes but a heavy low-scoring supporting feature drags score down.
    evidence = [
        ev("f1", EvidenceStatus.PASS),
        ev("f2", EvidenceStatus.PASS),
        ev("serial", EvidenceStatus.PASS),
        ev("anomaly", EvidenceStatus.INCONCLUSIVE),
    ]
    req = DecisionRequest(
        context=DecisionContext(),
        evidence=evidence,
        mandatory_feature_ids=MANDATORY,
        weights={"f1": 2.0, "f2": 1.0, "serial": 1.0, "anomaly": 3.0},
        policy=DecisionPolicy(pass_threshold=0.9, review_threshold=0.6),
    )
    decision = engine.evaluate(req)
    assert decision.result is AuthenticationResult.REVIEW
    assert 0.6 <= decision.evidence_score < 0.9


def test_profile_without_mandatory_features_requires_review():
    req = DecisionRequest(
        context=DecisionContext(),
        evidence=[ev("f1", EvidenceStatus.PASS)],
        mandatory_feature_ids=(),
    )
    decision = engine.evaluate(req)
    assert decision.result is AuthenticationResult.REVIEW
    assert decision.reason_codes() == (ReasonCode.NO_EVIDENCE,)


def test_policy_validation_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        DecisionPolicy(pass_threshold=0.5, review_threshold=0.9)


def test_policy_validation_rejects_unsafe_missing_outcome():
    with pytest.raises(ValueError):
        DecisionPolicy(missing_evidence_outcome=AuthenticationResult.PASS)


def test_evidence_validation_rejects_out_of_range_score():
    with pytest.raises(ValueError):
        Evidence("f1", EvidenceKind.TEMPLATE_MATCH, EvidenceStatus.PASS, score=1.5)
