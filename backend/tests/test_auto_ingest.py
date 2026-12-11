"""Automatic ingestion: folder watch -> analyze -> dedupe -> per-device decisions."""

import cv2
import numpy as np
import pytest

from banknoteai.application.auth import AuthService
from banknoteai.application.authentication import AuthenticationService
from banknoteai.application.auto_ingest import AutoIngestService
from banknoteai.config import Settings
from banknoteai.domain.decision import DecisionEngine
from banknoteai.domain.enums import ActorRole
from banknoteai.infrastructure.db.session import (
    create_engine_from_settings,
    create_session_factory,
    init_schema,
)
from banknoteai.infrastructure.db.uow import SqlUnitOfWork
from banknoteai.infrastructure.registry_provider import DbProfileProvider, seed_profiles
from banknoteai.infrastructure.security.crypto import AesGcmCipher
from banknoteai.infrastructure.security.jwt import JwtIssuer
from banknoteai.infrastructure.storage.evidence import EncryptedEvidenceStore
from banknoteai.vision.pipeline import VisionPipeline
from banknoteai.vision.templates import FileSystemTemplateRepository


@pytest.fixture()
def ingest_setup(tmp_path):
    settings = Settings(
        _env_file=None,
        env="test",
        database_url=f"sqlite:///{tmp_path / 'auto.db'}",
        evidence_dir=tmp_path / "evidence",
        models_dir=tmp_path / "models",
        enable_ocr=False,
        jwt_secret="test-secret-for-auto-ingest-0123456789",
        evidence_encryption_key="test-evidence-key-for-auto-ingest-0123456789",
    )
    engine = create_engine_from_settings(settings)
    init_schema(engine)
    factory = create_session_factory(engine)
    seed_profiles(factory, settings.registry_dir)
    uow_factory = lambda: SqlUnitOfWork(factory)  # noqa: E731
    AuthService(uow_factory, JwtIssuer(settings)).bootstrap_user(
        username="admin",
        email="admin@example.test",
        password="test-password-123",
        role=ActorRole.ADMIN,
    )
    watch = tmp_path / "watch"
    watch.mkdir()
    for name, seed in (("note-a.png", 1), ("note-b.png", 2)):
        image = np.random.default_rng(seed).integers(60, 200, (64, 128, 3), dtype=np.uint8)
        cv2.imwrite(str(watch / name), image)
    (watch / "notes.txt").write_text("not an image", encoding="utf-8")

    authentication = AuthenticationService(
        uow_factory=uow_factory,
        profiles=DbProfileProvider(factory, settings.registry_dir),
        pipeline=VisionPipeline(
            FileSystemTemplateRepository(tmp_path / "templates"), enable_ocr=False
        ),
        evidence_store=EncryptedEvidenceStore(
            tmp_path / "evidence", AesGcmCipher(settings.evidence_encryption_key)
        ),
        engine=DecisionEngine(),
    )
    service = AutoIngestService(
        uow_factory,
        authentication,
        watch_dir=watch,
        profile_key="INR:500:2016",
        device_serial="AUTO-INGEST-TEST",
        username="admin",
    )
    return service, factory


def test_scan_once_processes_new_images_and_dedupes(ingest_setup):
    service, factory = ingest_setup
    first = service.scan_once()
    assert first["processed"] == 2 and first["errors"] == 0
    second = service.scan_once()
    assert second["processed"] == 0 and second["skipped"] == 2

    with factory() as session:
        from banknoteai.infrastructure.db.repositories import DecisionRepository, DeviceRepository

        device = DeviceRepository(session).by_serial("AUTO-INGEST-TEST")
        assert device is not None
        assert "MAGNETIC" in device.channels and "RGB_FRONT" in device.channels
        rows = DecisionRepository(session).list(device_id=device.id, limit=10)
        assert len(rows) == 2
        assert all(row.result != "PASS" for row in rows)  # screening mode invariant
        by_sha = DecisionRepository(session).by_image_sha(rows[0].image_sha256, "INR:500:2016")
        assert by_sha is not None and by_sha.id == rows[0].id


def test_scan_once_reports_missing_service_user(ingest_setup):
    service, _factory = ingest_setup
    service.username = "ghost-operator"
    summary = service.scan_once()
    assert summary["processed"] == 0
    assert "not found" in summary["error"]
