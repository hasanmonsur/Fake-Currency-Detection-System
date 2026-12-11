import json
from types import SimpleNamespace

import numpy as np
import pytest

from banknoteai.application.models import ModelService, canonical_manifest_bytes
from banknoteai.domain.decision import DecisionEngine
from banknoteai.domain.enums import AuthenticationResult, EvidenceKind, EvidenceStatus, ReasonCode
from banknoteai.domain.errors import ModelRejectedError
from banknoteai.domain.models import (
    CurrencyProfile,
    DecisionContext,
    DecisionRequest,
    Evidence,
    FeatureSpec,
)
from banknoteai.infrastructure.security.crypto import (
    generate_signing_keypair,
    sha256_hex,
    sign_bytes,
)
from banknoteai.infrastructure.storage.evidence import ModelBundleStore
from banknoteai.vision.onnx import OnnxRuntime
from banknoteai.vision.pipeline import VisionPipeline


def test_screening_cannot_issue_pass_even_when_every_feature_passes():
    evidence = [Evidence("f", EvidenceKind.CLASSIFIER, EvidenceStatus.PASS, confidence=1)]
    decision = DecisionEngine().evaluate(
        DecisionRequest(
            context=DecisionContext(authentication_authorized=False),
            evidence=evidence,
            mandatory_feature_ids=["f"],
        )
    )
    assert decision.result == AuthenticationResult.REVIEW
    assert ReasonCode.SCREENING_ONLY in decision.reason_codes()
    evidence[0] = Evidence("f", EvidenceKind.CLASSIFIER, EvidenceStatus.FAIL, confidence=1)
    decision = DecisionEngine().evaluate(
        DecisionRequest(
            context=DecisionContext(authentication_authorized=False),
            evidence=evidence,
            mandatory_feature_ids=["f"],
        )
    )
    assert decision.result == AuthenticationResult.SUSPECT


@pytest.mark.parametrize("prediction", [{"TEST_1_A": 0.51, "other": 0.49}, {"other": 1.0}])
def test_uncertain_or_unknown_classifier_is_inconclusive(prediction):
    classifier = SimpleNamespace(name="test", classify=lambda image: prediction)
    profile = CurrencyProfile(
        "TEST",
        1,
        "A",
        "1",
        features=(FeatureSpec("recognition", "recognition", EvidenceKind.CLASSIFIER),),
    )
    outcome = VisionPipeline(None, classifier=classifier, enable_ocr=False).verify(
        profile, np.zeros((224, 448, 3), dtype=np.uint8)
    )
    assert outcome.evidence[0].status == EvidenceStatus.INCONCLUSIVE


def test_anomaly_score_does_not_invent_confidence_or_authenticate():
    anomaly = SimpleNamespace(name="research", score=lambda image: 0.01)
    profile = CurrencyProfile(
        "TEST", 1, "A", "1", features=(FeatureSpec("anomaly", "anomaly", EvidenceKind.ANOMALY),)
    )
    evidence = (
        VisionPipeline(None, anomaly=anomaly, enable_ocr=False)
        .verify(profile, np.zeros((224, 448, 3), dtype=np.uint8))
        .evidence[0]
    )
    assert evidence.status == EvidenceStatus.INCONCLUSIVE
    assert evidence.confidence is None


def signed_model(tmp_path, **extra):
    key = generate_signing_keypair()
    store = ModelBundleStore(tmp_path)
    storage_key, digest = store.put("test.onnx", b"TEST-NOT-A-TRAINED-MODEL")
    manifest = {
        "name": "test",
        "version": "1",
        "kind": "classifier",
        "artifact_sha256": digest,
        **extra,
    }
    model = SimpleNamespace(
        manifest=manifest,
        storage_key=storage_key,
        sha256=digest,
        signature=sign_bytes(key.private_key_pem, canonical_manifest_bytes(manifest)),
    )
    service = ModelService(lambda: None, store, pinned_public_keys=[key.public_pem().decode()])
    return service, model, store


def test_activation_rechecks_tampered_artifact_and_revoked_signer(tmp_path):
    service, model, store = signed_model(tmp_path)
    service.verify_for_activation(model)
    store.path(model.storage_key).write_bytes(b"tampered")
    with pytest.raises(ModelRejectedError, match="digest mismatch"):
        service.verify_for_activation(model)
    service.pinned_public_keys = []
    with pytest.raises(ModelRejectedError, match="no pinned"):
        service.verify_for_activation(model)


def test_production_and_untrained_models_cannot_activate(tmp_path):
    service, model, _ = signed_model(tmp_path)
    service.require_commercial_release = True
    with pytest.raises(ModelRejectedError, match="independent qualification"):
        service.verify_for_activation(model)
    service, model, _ = signed_model(tmp_path, training_status="UNTRAINED")
    with pytest.raises(ModelRejectedError, match="untrained"):
        service.verify_for_activation(model)


def test_manifest_must_be_object(tmp_path):
    service = ModelService(lambda: None, ModelBundleStore(tmp_path), pinned_public_keys=[])
    with pytest.raises(ModelRejectedError, match="JSON object"):
        service.register(
            actor=SimpleNamespace(role="ADMIN"),
            manifest_bytes=json.dumps([]).encode(),
            signature="",
            artifact=b"data",
            filename="test.onnx",
        )


@pytest.mark.parametrize("bad", ["nan_mean", "infinite_std", "input_shape", "batch", "output_name"])
def test_onnx_rejects_malformed_contracts(monkeypatch, tmp_path, bad):
    import onnxruntime

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [
                SimpleNamespace(
                    name="image",
                    type="tensor(float)",
                    shape=[1, 3, 4, 8] if bad != "input_shape" else [1, 4, 8, 3],
                )
            ]

        def get_outputs(self):
            return [SimpleNamespace(name="scores")]

        def run(self, *args):
            return [np.array([[0.5, 0.5], [0.5, 0.5]])]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    config = {"size": [8, 4], "labels": ["a", "b"]}
    if bad == "nan_mean":
        config["mean"] = [float("nan"), 0, 0]
    if bad == "infinite_std":
        config["std"] = [1, 1, float("inf")]
    if bad == "output_name":
        config["output_name"] = "absent"
    with pytest.raises(ValueError):
        OnnxRuntime(
            tmp_path / "test.onnx", {"name": "test", "version": "1", "runtime": config}
        ).classify(np.zeros((4, 8, 3), dtype=np.uint8))


def test_training_refuses_fixture_images_without_verified_metadata(tmp_path):
    from banknoteai.ml.dataset import DatasetManifest
    from banknoteai.ml.train_screening import prepare_samples

    data = b"NOT-A-NOTE"
    (tmp_path / "test.bin").write_bytes(data)
    manifest = DatasetManifest.model_validate(
        {
            "dataset_id": "TEST",
            "version": "1",
            "sources": [
                {"id": "test", "owner": "test", "license_name": "TEST", "license_reference": "TEST"}
            ],
            "samples": [
                {
                    "id": "1",
                    "physical_note_id": "TEST",
                    "source_id": "test",
                    "profile_key": "TEST:1:A",
                    "side": "front",
                    "channel": "RGB_FRONT",
                    "file_path": "test.bin",
                    "sha256": sha256_hex(data),
                    "authenticity": "unknown",
                    "split": "train",
                    "acquisition_id": "TEST",
                    "device_id": "TEST",
                    "calibration_id": "TEST",
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="not eligible"):
        prepare_samples(manifest, tmp_path, "TEST:1:A")


def test_expired_revoked_and_malformed_expiry_models_cannot_activate(tmp_path):
    service, model, _ = signed_model(tmp_path, expires_at="2020-01-01T00:00:00+00:00")
    with pytest.raises(ModelRejectedError, match="expired"):
        service.verify_for_activation(model)
    service, model, _ = signed_model(tmp_path, revoked=True)
    with pytest.raises(ModelRejectedError, match="revoked"):
        service.verify_for_activation(model)
    service, model, _ = signed_model(tmp_path, expires_at="not-a-date")
    with pytest.raises(ModelRejectedError, match="ISO-8601"):
        service.verify_for_activation(model)
    service, model, _ = signed_model(tmp_path, expires_at="2999-01-01T00:00:00+00:00")
    service.verify_for_activation(model)  # far-future expiry remains usable


def test_manifest_profile_binding_fails_closed_and_passes_when_registered(tmp_path):
    # No DB handle -> no registry proof -> fail closed.
    service, model, _ = signed_model(tmp_path, profile_key="TEST:1:A")
    with pytest.raises(ModelRejectedError, match="not in the approved registry"):
        service.verify_for_activation(model)

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from banknoteai.infrastructure.db.base import Base
    from banknoteai.infrastructure.db.models import CurrencyProfileRecord
    from banknoteai.infrastructure.db.uow import SqlUnitOfWork

    engine = create_engine(f"sqlite:///{tmp_path / 'models.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as session:
        session.add(
            CurrencyProfileRecord(
                key="TEST:1:A", version="1", payload={}, checksum="x", enabled=True
            )
        )
        session.commit()

    service.uow_factory = lambda: SqlUnitOfWork(factory)
    service.verify_for_activation(model)  # registered profile binding passes

    service2, model2, _ = signed_model(tmp_path, profile_key="TEST:9:Z")
    service2.uow_factory = lambda: SqlUnitOfWork(factory)
    with pytest.raises(ModelRejectedError, match="not in the approved registry"):
        service2.verify_for_activation(model2)


def test_decision_context_and_evidence_round_trip():
    from banknoteai.domain.enums import CaptureChannel, DeviceStatus

    ctx = DecisionContext(
        device_status=DeviceStatus.DEGRADED,
        image_quality_ok=False,
        image_quality_score=0.25,
        missing_channels=(CaptureChannel.UV,),
        authentication_authorized=False,
    )
    assert DecisionContext.from_dict(ctx.to_dict()) == ctx
    ev = Evidence(
        "f",
        EvidenceKind.TEMPLATE_MATCH,
        EvidenceStatus.FAIL,
        score=0.1,
        confidence=0.2,
        metrics={"a": 1},
    )
    assert Evidence.from_dict(ev.to_dict()) == ev


def test_schema_drift_detection(tmp_path):
    from sqlalchemy import create_engine, text

    from banknoteai.infrastructure.db.session import (
        SchemaDriftError,
        assert_schema_current,
        init_schema,
        schema_drift,
    )

    engine = create_engine(f"sqlite:///{tmp_path / 'drift.db'}")
    init_schema(engine)
    assert_schema_current(engine)  # fresh schema has no drift
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE users DROP COLUMN must_change_password"))
    assert schema_drift(engine)["users"] == ["must_change_password"]
    with pytest.raises(SchemaDriftError, match="must_change_password"):
        assert_schema_current(engine)


def test_dead_letter_requeue_requires_admin_or_service(tmp_path):
    from sqlalchemy import create_engine

    from banknoteai.application.sync import SyncService
    from banknoteai.domain.errors import NotAuthorizedError
    from banknoteai.infrastructure.db.base import Base
    from banknoteai.infrastructure.db.models import OutboxMessage
    from banknoteai.infrastructure.db.session import create_session_factory
    from banknoteai.infrastructure.db.uow import SqlUnitOfWork

    engine = create_engine(f"sqlite:///{tmp_path / 'sync.db'}")
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    with factory() as session:
        message = OutboxMessage(
            aggregate_type="decision",
            aggregate_id="d1",
            idempotency_key="decision:d1",
            payload={"type": "decision.created"},
            status="DEAD",
            attempts=3,
            last_error="boom",
        )
        session.add(message)
        session.flush()
        message_id = message.id
        session.commit()

    service = SyncService(lambda: SqlUnitOfWork(factory), max_attempts=3)
    operator = SimpleNamespace(username="op", role="OPERATOR")
    with pytest.raises(NotAuthorizedError):
        service.dead_letter(actor=operator)
    with pytest.raises(NotAuthorizedError):
        service.requeue(message_id=message_id, actor=operator)

    admin = SimpleNamespace(username="root", role="ADMIN")
    assert service.dead_letter(actor=admin)[0].id == message_id
    requeued = service.requeue(message_id=message_id, actor=admin)
    assert requeued.status == "PENDING"
    assert requeued.attempts == 0
    assert requeued.last_error is None
