"""Regression tests using user-supplied note photos, without authenticity labels."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_api import bootstrap, login

from banknoteai.domain.decision import DecisionEngine
from banknoteai.domain.enums import AuthenticationResult, EvidenceKind, EvidenceStatus, ReasonCode
from banknoteai.domain.models import (
    CurrencyProfile,
    DecisionContext,
    DecisionRequest,
    FeatureSpec,
)
from banknoteai.infrastructure.db.models import DecisionRecord, OutboxMessage
from banknoteai.infrastructure.security.crypto import AesGcmCipher
from banknoteai.infrastructure.storage.evidence import EncryptedEvidenceStore
from banknoteai.vision.pipeline import VisionPipeline
from banknoteai.vision.preprocess import ImagePreprocessor

FIXTURES = Path(__file__).parent / "fixtures" / "taka"
IMAGES = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))["images"]
HIGH_RES = next(row for row in IMAGES if row["width"] >= 900)


@pytest.fixture
def taka_client(client):
    # Use the real upload limit; the general API fixture deliberately uses 1 KiB.
    client.app.state.settings.max_upload_bytes = 25 * 1024 * 1024
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    return client


@pytest.mark.parametrize("sample", IMAGES, ids=lambda row: row["filename"])
def test_taka_original_pixels_and_quality_gate(sample):
    data = (FIXTURES / sample["filename"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sample["sha256"]
    assert sample["authenticity_label"] is None
    preprocessor = ImagePreprocessor()
    decoded = preprocessor.decode(data)
    assert decoded.shape == (sample["height"], sample["width"], 3)
    processed = preprocessor.process(decoded)
    assert processed.original_size == (sample["width"], sample["height"])
    assert processed.bgr.shape == (519, 1167, 3)
    assert np.isfinite(processed.quality.score)
    assert 0 <= processed.quality.score <= 1
    if sample["width"] < 900 or sample["height"] < 400:
        assert not processed.quality.ok
        assert any(reason.startswith("resolution ") for reason in processed.quality.reasons)
        # Upscaling to the canonical frame must not erase the original quality failure.
        decision = DecisionEngine().evaluate(
            DecisionRequest(
                context=DecisionContext(image_quality_ok=processed.quality.ok),
                evidence=[],
                mandatory_feature_ids=["missing-verifier"],
            )
        )
        assert decision.result is AuthenticationResult.RESCAN
        assert ReasonCode.INSUFFICIENT_IMAGE_QUALITY in decision.reason_codes()


@pytest.mark.parametrize("sample", IMAGES, ids=lambda row: row["filename"])
def test_taka_upload_is_unsupported_and_evidence_is_preserved(taka_client, sample):
    data = (FIXTURES / sample["filename"]).read_bytes()
    # Deliberately unknown BDT key: no denomination/series recognition is asserted.
    response = taka_client.post(
        "/api/v1/decisions/analyze",
        params={"profile_key": "BDT:UNKNOWN:UNAPPROVED"},
        files={"file": (sample["filename"], data, sample["content_type"])},
    )
    assert response.status_code == 201, response.text
    decision = response.json()
    assert decision["result"] == "UNSUPPORTED"
    assert decision["evidence"] == []
    assert decision["image_sha256"] == sample["sha256"]
    assert [r["code"] for r in decision["reasons"]] == ["UNSUPPORTED_CURRENCY"]
    settings = taka_client.app.state.settings
    store = EncryptedEvidenceStore(
        settings.evidence_dir, AesGcmCipher(settings.evidence_encryption_key)
    )
    storage_key = decision["evidence_refs"][0]
    assert store.get(storage_key, expected_sha256=sample["sha256"]) == data
    assert (settings.evidence_dir / storage_key).read_bytes() != data
    with taka_client.app.state.session_factory() as session:
        assert session.get(DecisionRecord, decision["id"]).result == "UNSUPPORTED"
        message = session.query(OutboxMessage).filter_by(aggregate_id=decision["id"]).one()
        assert message.status == "PENDING"
        assert message.payload["image_sha256"] == sample["sha256"]
    assert taka_client.get(f"/api/v1/decisions/{decision['id']}").json()["result"] == "UNSUPPORTED"
    assert taka_client.get("/api/v1/audit/verify").json()["ok"] is True


@pytest.mark.parametrize("sample", IMAGES, ids=lambda row: row["filename"])
def test_taka_truncated_header_is_rejected_without_persistence(taka_client, sample):
    data = (FIXTURES / sample["filename"]).read_bytes()[:16]
    response = taka_client.post(
        "/api/v1/decisions/analyze",
        params={"profile_key": "BDT:UNKNOWN:UNAPPROVED"},
        files={"file": (sample["filename"], data, sample["content_type"])},
    )
    assert response.status_code == 400, response.text
    with taka_client.app.state.session_factory() as session:
        assert session.query(DecisionRecord).count() == 0
        assert session.query(OutboxMessage).count() == 0
    assert not list(taka_client.app.state.settings.evidence_dir.rglob("*.bin"))


@pytest.mark.parametrize(
    "degradation, reason",
    [
        ("dark", "exposure out of range"),
        ("glare", "specular glare"),
        ("blur", "image is blurred"),
    ],
)
def test_degraded_note_photo_requires_rescan(degradation, reason):
    preprocessor = ImagePreprocessor()
    original = preprocessor.decode((FIXTURES / HIGH_RES["filename"]).read_bytes())
    if degradation == "dark":
        image = (original.astype(np.float32) * 0.03).astype(np.uint8)
    elif degradation == "glare":
        image = original.copy()
        image[: image.shape[0] // 2] = 255
    else:
        image = cv2.GaussianBlur(original, (61, 61), 20)
    quality = preprocessor.process(image).quality
    assert not quality.ok
    assert any(reason in detail for detail in quality.reasons)
    decision = DecisionEngine().evaluate(
        DecisionRequest(
            context=DecisionContext(image_quality_ok=quality.ok),
            evidence=[],
            mandatory_feature_ids=["missing-verifier"],
        )
    )
    assert decision.result is AuthenticationResult.RESCAN


def test_large_note_photo_cannot_replace_missing_model_evidence():
    # A test-only profile exercises the pipeline contract; it is never registered.
    feature = FeatureSpec("bdt.classifier", "Test-only classifier", EvidenceKind.CLASSIFIER)
    profile = CurrencyProfile("BDT", 1000, "TEST-ONLY", "test", features=(feature,))
    image = ImagePreprocessor().decode((FIXTURES / HIGH_RES["filename"]).read_bytes())
    outcome = VisionPipeline(templates=None, enable_ocr=False).verify(profile, image)
    assert outcome.preprocessed.quality.ok
    assert outcome.evidence[0].status is EvidenceStatus.UNAVAILABLE
    decision = DecisionEngine().evaluate(
        DecisionRequest(
            context=DecisionContext(image_quality_ok=outcome.preprocessed.quality.ok),
            evidence=outcome.evidence,
            mandatory_feature_ids=[feature.id],
            weights=profile.weights,
            profile_key=profile.key,
        )
    )
    assert decision.result is AuthenticationResult.REVIEW
    assert ReasonCode.MANDATORY_EVIDENCE_MISSING in decision.reason_codes()
