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
        profile_key="BDT:500:2023",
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
        by_sha = DecisionRepository(session).by_image_sha(rows[0].image_sha256, "BDT:500:2023")
        assert by_sha is not None and by_sha.id == rows[0].id


def test_scan_once_reports_missing_service_user(ingest_setup):
    service, _factory = ingest_setup
    service.username = "ghost-operator"
    summary = service.scan_once()
    assert summary["processed"] == 0
    assert "not found" in summary["error"]


def test_cron_scheduler_due_failure_and_run_now():
    from datetime import UTC, datetime, timedelta

    from banknoteai.application.cron import CronJob, CronScheduler

    calls = {"ok": 0}

    def ok_job():
        calls["ok"] += 1
        return {"done": calls["ok"]}

    def bad_job():
        raise RuntimeError("boom")

    scheduler = CronScheduler(
        [
            CronJob("ok-job", 60, ok_job),
            CronJob("bad-job", 60, bad_job),
        ]
    )
    now = datetime.now(UTC)
    assert scheduler.run_due(now) == ["ok-job", "bad-job"]  # order by registration
    assert calls["ok"] == 1
    status = {j["name"]: j for j in scheduler.status()}
    assert status["ok-job"]["last_result"] == {"done": 1}
    assert status["bad-job"]["last_error"] == "RuntimeError: boom"
    assert status["ok-job"]["next_run_at"] is not None
    # Not due again until the interval passes.
    assert scheduler.run_due(now + timedelta(seconds=30)) == []
    ran = scheduler.run_due(now + timedelta(seconds=61))
    assert "ok-job" in ran and calls["ok"] == 2
    assert scheduler.run_now("ok-job")["runs"] == 3
    with pytest.raises(KeyError):
        scheduler.run_now("missing-job")


def test_ocr_backfill_creates_teaching_samples_once(ingest_setup, tmp_path):
    from banknoteai.application.auto_ingest import OcrBackfillService
    from banknoteai.application.learning import LearningService

    service, factory = ingest_setup
    service.scan_once()  # creates decisions with retained images

    learning = LearningService(
        uow_factory=lambda: SqlUnitOfWork(factory),
        evidence_store=EncryptedEvidenceStore(
            tmp_path / "evidence",
            AesGcmCipher("test-evidence-key-for-auto-ingest-0123456789"),
        ),
        enable_ocr=False,
    )
    backfill = OcrBackfillService(
        lambda: SqlUnitOfWork(factory),
        service.authentication,
        learning,
        username="admin",
        batch_size=5,
    )
    first = backfill.run_once()
    assert first["created"] == 2 and first["errors"] == 0
    second = backfill.run_once()
    assert second["created"] == 0 and second["checked"] == 0

    samples = learning.list_samples(profile_key="BDT:500:2023")
    assert len(samples) == 2
    assert all(s.authenticity == "unknown" for s in samples)
    assert all(s.note and "auto-read cron" in s.note for s in samples)


def test_system_jobs_endpoint_lists_and_runs_jobs(tmp_path):
    from fastapi.testclient import TestClient
    from test_api import bootstrap, login

    from banknoteai.api.main import create_app
    from banknoteai.config import Settings

    watch = tmp_path / "watch"
    watch.mkdir()
    settings = Settings(
        _env_file=None,
        env="test",
        database_url=f"sqlite:///{tmp_path / 'sys.db'}",
        evidence_dir=tmp_path / "evidence",
        models_dir=tmp_path / "models",
        enable_ocr=False,
        jwt_secret="test-secret-for-system-jobs-0123456789",
        evidence_encryption_key="test-evidence-key-for-system-0123456789",
        auto_ingest_enabled=True,
        auto_ingest_interval_seconds=3600,
        ocr_backfill_interval_seconds=3600,
        watch_dir=watch,
        auto_user_username="admin",
    )
    with TestClient(create_app(settings)) as client:
        bootstrap(client)
        client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
        jobs = client.get("/api/v1/system/jobs")
        assert jobs.status_code == 200, jobs.text
        names = {j["name"] for j in jobs.json()}
        assert {"folder-ingest", "ocr-backfill"} <= names
        ran = client.post("/api/v1/system/jobs/ocr-backfill/run")
        assert ran.status_code == 200, ran.text
        assert ran.json()["last_result"]["checked"] == 0
        assert client.post("/api/v1/system/jobs/nope/run").status_code == 404


def test_reset_analysis_data_clears_and_allows_retake(ingest_setup):
    from banknoteai.application.auto_ingest import reset_analysis_data

    service, factory = ingest_setup
    assert service.scan_once()["processed"] == 2
    with service.uow_factory() as uow:
        admin = uow.users.by_username("admin")
        rows = uow.decisions.list(limit=10)
        uow.commit()
    store = service.authentication.evidence_store
    shas = [row.image_sha256 for row in rows]
    assert all(sha and store.get(f"{sha[:2]}/{sha}.bin", expected_sha256=sha) for sha in shas)

    # An orphaned blob from an earlier era (no decision/sample references it)
    # must be purged by the reset as well.
    orphan = store.put(b"orphaned analysis image")
    with service.uow_factory() as uow:
        from banknoteai.infrastructure.db.models import EvidenceObject

        uow.evidence_objects.add(
            EvidenceObject(
                sha256=orphan.sha256,
                storage_key=orphan.storage_key,
                content_type="image/png",
                size_bytes=orphan.size_bytes,
                encrypted=orphan.encrypted,
            )
        )
        uow.commit()

    result = reset_analysis_data(service.uow_factory, admin, evidence_store=store)
    assert result["decisions_deleted"] == 2
    assert result["evidence_objects_deleted"] == 3
    assert result["note_images_deleted"] == 3  # retained note-image blobs purged
    for sha in shas:
        with pytest.raises(FileNotFoundError):
            store.get(f"{sha[:2]}/{sha}.bin")
    with pytest.raises(FileNotFoundError):
        store.get(orphan.storage_key)
    with service.uow_factory() as uow:
        assert uow.decisions.list(limit=10) == []
        assert uow.evidence_objects.list_all() == []
    # Retake: the same watch folder is processed again from scratch.
    assert service.scan_once()["processed"] == 2


def test_scan_once_routes_images_to_best_profile_by_detected_currency(ingest_setup):
    """OCR says taka 500 -> BDT:500 profile, even if the configured fallback is INR."""
    service, factory = ingest_setup
    service.profile_key = "USD:100:2023"  # configured fallback (wrong currency on purpose)
    service.route_by_ocr = True
    service.ocr_reader = lambda image: {  # noqa: E731 - test stub
        "text": "পাঁচশত টাকা\nবাংলাদেশ ব্যাংক",
        "denominations": [{"raw": "500", "suggested": 500, "exact": True}],
    }

    summary = service.scan_once()
    assert summary["processed"] == 2 and summary["errors"] == 0
    assert summary["profiles"] == {"BDT:500:2023": 2}
    assert summary["routing"] == {"exact": 2}
    assert summary["profile_key"] == "USD:100:2023"  # fallback reported unchanged

    # Dedupe happens under the routed profile, so a rescan skips both images.
    assert service.scan_once()["skipped"] == 2

    with factory() as session:
        from banknoteai.infrastructure.db.repositories import DecisionRepository

        rows = DecisionRepository(session).list(limit=10)
        assert len(rows) == 2
        assert {row.profile_key for row in rows} == {"BDT:500:2023"}
        assert all(row.result != "PASS" for row in rows)  # routing never bypasses evidence
        for row in rows:  # detected currency/denomination persisted for transparency
            routing = (row.context or {}).get("routing") or {}
            assert routing.get("detected_currency") == "BDT"
            assert routing.get("detected_denomination") == 500
            assert routing.get("basis") == "exact"
            assert routing.get("profile_key") == "BDT:500:2023"


def test_scan_once_routing_ocr_failure_uses_fallback_profile(ingest_setup):
    service, _factory = ingest_setup
    service.route_by_ocr = True

    def exploding_reader(image):
        raise RuntimeError("ocr engine unavailable")

    service.ocr_reader = exploding_reader
    summary = service.scan_once()
    assert summary["processed"] == 2 and summary["errors"] == 0
    assert summary["profiles"] == {"BDT:500:2023": 2}
    assert summary["routing"] == {"fallback": 2}


def test_cron_jobs_do_not_block_each_other():
    import threading

    from banknoteai.application.cron import CronJob, CronScheduler

    started = threading.Event()
    release = threading.Event()

    def slow():
        started.set()
        release.wait(timeout=30)
        return {"slow": True}

    scheduler = CronScheduler(
        [
            CronJob("slow-job", 60, slow),
            CronJob("fast-job", 60, lambda: {"fast": True}),
        ]
    )
    slow_thread = threading.Thread(target=lambda: scheduler.run_now("slow-job"), daemon=True)
    slow_thread.start()
    assert started.wait(timeout=5)

    outcome: dict = {}
    fast_thread = threading.Thread(
        target=lambda: outcome.update(scheduler.run_now("fast-job")), daemon=True
    )
    fast_thread.start()
    fast_thread.join(timeout=10)
    finished_before_release = not fast_thread.is_alive()
    release.set()
    slow_thread.join(timeout=10)
    assert finished_before_release
    assert outcome.get("last_result") == {"fast": True}


def test_scan_once_caches_routing_ocr_by_image_sha(ingest_setup):
    service, _factory = ingest_setup
    service.route_by_ocr = True
    calls = {"n": 0}

    def counting_reader(image):
        calls["n"] += 1
        return {"text": "পাঁচশত টাকা", "denominations": []}

    service.ocr_reader = counting_reader
    first = service.scan_once()
    assert first["processed"] == 2 and calls["n"] == 2
    second = service.scan_once()
    assert second["processed"] == 0 and second["skipped"] == 2
    assert calls["n"] == 2  # cached routing: no re-OCR just to dedupe-skip
