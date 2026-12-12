"""Ops features: cron on/off persistence, email alert rules/dispatch,
forgot-password flow, and the decisions report endpoint."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from test_api import bootstrap, login

from banknoteai.api.main import create_app
from banknoteai.application.alerts import AlertService
from banknoteai.config import Settings
from banknoteai.infrastructure.db.models import AuditEvent, DecisionRecord, JobSettingRecord


@pytest.fixture()
def ops_client(tmp_path):
    watch = tmp_path / "watch"
    watch.mkdir()
    settings = Settings(
        _env_file=None,
        env="test",
        database_url=f"sqlite:///{tmp_path / 'ops.db'}",
        evidence_dir=tmp_path / "evidence",
        models_dir=tmp_path / "models",
        enable_ocr=False,
        jwt_secret="test-secret-for-ops-features-0123456789",
        evidence_encryption_key="test-evidence-key-for-ops-0123456789",
        auto_ingest_enabled=True,
        auto_ingest_interval_seconds=3600,
        ocr_backfill_interval_seconds=3600,
        watch_dir=watch,
        auto_user_username="admin",
    )
    with TestClient(create_app(settings)) as client:
        bootstrap(client)
        client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
        yield client


def _solid_png():
    import cv2
    import numpy as np

    ok, encoded = cv2.imencode(".png", np.zeros((32, 64, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def test_cron_job_toggle_persists_and_requires_admin(ops_client):
    client = ops_client
    jobs = {j["name"]: j for j in client.get("/api/v1/system/jobs").json()}
    assert jobs["folder-ingest"]["enabled"] is True

    toggled = client.patch("/api/v1/system/jobs/folder-ingest/enabled", json={"enabled": False})
    assert toggled.status_code == 200, toggled.text
    assert toggled.json()["enabled"] is False
    assert (
        client.patch("/api/v1/system/jobs/nope/enabled", json={"enabled": True}).status_code == 404
    )

    factory = client.app.state.session_factory
    with factory() as session:
        row = session.scalar(
            select(JobSettingRecord).where(JobSettingRecord.name == "folder-ingest")
        )
        assert row is not None and row.enabled is False
        assert (
            session.scalar(
                select(func.count())
                .select_from(AuditEvent)
                .where(AuditEvent.action == "system.job_toggled")
            )
            >= 1
        )

    # Operator tokens cannot toggle jobs.
    client.post(
        "/api/v1/users/",
        json={
            "username": "op1",
            "email": "op1@example.test",
            "password": "op-password-12345",
            "must_change_password": False,
            "role": "OPERATOR",
        },
    )
    op_login = client.post(
        "/api/v1/auth/login",
        json={"username": "op1", "password": "op-password-12345"},
    )
    op_token = op_login.json()["access_token"]
    client.headers["Authorization"] = f"Bearer {op_token}"
    assert (
        client.patch(
            "/api/v1/system/jobs/folder-ingest/enabled", json={"enabled": True}
        ).status_code
        == 403
    )


def test_alert_rule_crud_and_dispatch_skip_without_smtp(ops_client):
    client = ops_client
    created = client.post(
        "/api/v1/system/alerts",
        json={
            "name": "Rescan watcher",
            "branch": None,
            "device_id": None,
            "results": ["RESCAN"],
            "emails": ["ops@example.com"],
        },
    )
    assert created.status_code == 201, created.text
    rule_id = created.json()["id"]

    listing = client.get("/api/v1/system/alerts").json()
    assert listing["smtp_configured"] is False
    assert [r["id"] for r in listing["rules"]] == [rule_id]

    analyzed = client.post(
        "/api/v1/decisions/analyze?profile_key=BDT:100:2023",
        files={"file": ("note.png", _solid_png(), "image/png")},
    )
    assert analyzed.status_code == 201, analyzed.text
    assert analyzed.json()["result"] == "RESCAN"

    factory = client.app.state.session_factory
    with factory() as session:
        skipped = session.scalar(
            select(func.count()).select_from(AuditEvent).where(AuditEvent.action == "alert.skipped")
        )
        assert skipped >= 1

    assert (
        client.patch(f"/api/v1/system/alerts/{rule_id}/enabled", json={"enabled": False}).json()[
            "enabled"
        ]
        is False
    )
    assert client.delete(f"/api/v1/system/alerts/{rule_id}").status_code == 204
    assert client.delete(f"/api/v1/system/alerts/{rule_id}").status_code == 404
    assert (
        client.post(
            "/api/v1/system/alerts",
            json={"name": "Bad", "results": ["BOGUS"], "emails": ["ops@example.com"]},
        ).status_code
        == 400
    )


def test_alert_matching_with_fake_sender(ops_client):
    client = ops_client
    settings = client.app.state.settings
    factory = client.app.state.session_factory
    sent = []
    from banknoteai.infrastructure.db.uow import SqlUnitOfWork

    service = AlertService(
        lambda: SqlUnitOfWork(factory),
        settings,
        sender=lambda to, subject, body: sent.append((to, subject, body)),
    )
    with factory() as session:
        from banknoteai.infrastructure.db.models import User

        admin = session.scalar(select(User).where(User.username == "admin"))

    # Branch-scoped rule: enrol a device in branch Motijheel.
    device = client.post(
        "/api/v1/devices/",
        json={
            "name": "Counter 1",
            "serial_number": "ALERT-DEV-1",
            "location": "Motijheel",
        },
    ).json()
    service.create_rule(
        actor=admin,
        name="Motijheel suspects",
        device_id=None,
        branch="Motijheel",
        results=["SUSPECT"],
        emails=["branch@example.com"],
    )
    service.evaluate(
        decision_id="d1", result="SUSPECT", device_id=device["id"], profile_key="BDT:100:2023"
    )
    assert len(sent) == 1 and sent[0][0] == ["branch@example.com"]
    service.evaluate(
        decision_id="d2", result="REVIEW", device_id=device["id"], profile_key="BDT:100:2023"
    )
    service.evaluate(decision_id="d3", result="SUSPECT", device_id=None, profile_key="BDT:100:2023")
    assert len(sent) == 1  # wrong result / wrong branch (manual upload) do not match


def test_forgot_password_flow(ops_client):
    client = ops_client
    created = client.post(
        "/api/v1/users/",
        json={
            "username": "resetme",
            "email": "resetme@example.test",
            "password": "TempPass-12345",
            "must_change_password": False,
            "role": "OPERATOR",
        },
    )
    assert created.status_code == 201, created.text

    unknown = client.post("/api/v1/auth/forgot-password", json={"identifier": "no-such-user"})
    assert unknown.status_code == 200
    assert "dev_reset_token" not in unknown.json()  # never leak account existence

    requested = client.post(
        "/api/v1/auth/forgot-password", json={"identifier": "resetme@example.test"}
    )
    assert requested.status_code == 200
    token = requested.json()["dev_reset_token"]  # test env surfaces the token

    assert (
        client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": "BrandNewPass-67890"},
        ).status_code
        == 200
    )
    relogin = client.post(
        "/api/v1/auth/login",
        json={"username": "resetme", "password": "BrandNewPass-67890"},
    )
    assert relogin.status_code == 200, relogin.text
    assert relogin.json()["access_token"]
    # Single-use: replaying the token fails.
    assert (
        client.post(
            "/api/v1/auth/reset-password",
            json={"token": token, "new_password": "AnotherPass-11111"},
        ).status_code
        == 400
    )


def test_decisions_report_filters_and_counts(ops_client):
    client = ops_client
    admin_id = client.get("/api/v1/auth/me").json()["id"]
    factory = client.app.state.session_factory
    with factory() as session:
        for result, profile in (
            ("REVIEW", "BDT:100:2023"),
            ("REVIEW", "BDT:500:2023"),
            ("RESCAN", "BDT:100:2023"),
        ):
            session.add(
                DecisionRecord(
                    operator_id=admin_id,
                    profile_key=profile,
                    profile_version="0.1.0",
                    result=result,
                    evidence_score=0.5,
                    policy_version="test/1",
                    reasons=[],
                    evidence=[],
                    quality={},
                    context={},
                    evidence_refs=[],
                )
            )
        session.commit()

    report = client.get("/api/v1/decisions/reports/decisions?result=REVIEW").json()
    assert report["total"] == 2
    assert report["counts_by_result"] == {"REVIEW": 2}
    assert report["counts_by_profile"] == {"BDT:100:2023": 1, "BDT:500:2023": 1}
    assert all(item["result"] == "REVIEW" for item in report["items"])
    assert "generated_at" in report and report["filters"]["result"] == "REVIEW"

    by_profile = client.get("/api/v1/decisions/reports/decisions?profile_key=BDT:500:2023").json()
    assert by_profile["total"] == 1

    with factory() as session:
        audited = session.scalar(
            select(func.count())
            .select_from(AuditEvent)
            .where(AuditEvent.action == "report.decisions_generated")
        )
        assert audited >= 2


def test_daily_denomination_counts(ops_client):
    from datetime import UTC, datetime

    client = ops_client
    admin_id = client.get("/api/v1/auth/me").json()["id"]
    factory = client.app.state.session_factory
    routing500 = {"routing": {"detected_denomination": 500, "basis": "exact"}}
    routing60 = {"routing": {"detected_denomination": 60, "basis": "exact"}}
    with factory() as session:
        for profile, context in (
            ("BDT:500:2023", routing500),
            ("BDT:500:2023", routing500),
            ("BDT:60:2012", routing60),
            ("BDT:100:2023", {}),  # falls back to profile denomination 100
        ):
            session.add(
                DecisionRecord(
                    operator_id=admin_id,
                    profile_key=profile,
                    profile_version="0.1.0",
                    result="RESCAN",
                    evidence_score=0.35,
                    policy_version="test/1",
                    reasons=[],
                    evidence=[],
                    quality={},
                    context=context,
                    evidence_refs=[],
                )
            )
        session.commit()

    today = datetime.now(UTC).date().isoformat()
    body = client.get(f"/api/v1/decisions/reports/denomination-counts?date={today}").json()
    assert body["date"] == today
    assert body["total_notes"] == 4
    assert body["total_value"] == 500 * 2 + 60 + 100
    rows = {row["denomination"]: row for row in body["rows"]}
    assert rows[500] == {"denomination": 500, "count": 2, "value": 1000}
    assert rows[60] == {"denomination": 60, "count": 1, "value": 60}
    assert rows[100] == {"denomination": 100, "count": 1, "value": 100}

    empty = client.get("/api/v1/decisions/reports/denomination-counts?date=2000-01-01").json()
    assert empty["total_notes"] == 0 and empty["rows"] == []


def test_learning_sample_update_and_delete(ops_client):
    client = ops_client
    created = client.post(
        "/api/v1/learning/samples",
        data={
            "profile_key": "BDT:100:2023",
            "authenticity": "unknown",
            "side": "front",
            "physical_note_id": "T-1",
            "serial": "",
            "note": "Denomination 100. check",
        },
        files={"file": ("note.png", _solid_png(), "image/png")},
    )
    assert created.status_code == 201, created.text
    sample = created.json()
    sid, sha = sample["id"], sample["sha256"]

    got = client.get(f"/api/v1/learning/samples/{sid}")
    assert got.status_code == 200 and got.json()["authenticity"] == "unknown"

    patched = client.patch(
        f"/api/v1/learning/samples/{sid}",
        json={
            "profile_key": "BDT:500:2023",
            "authenticity": "genuine",
            "side": "back",
            "physical_note_id": "T-1",
            "serial": "999888",
            "note": "Denomination 500. verified against reference",
        },
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["authenticity"] == "genuine"
    assert patched.json()["profile_key"] == "BDT:500:2023"
    assert patched.json()["serial"] == "999888"

    assert (
        client.patch(
            f"/api/v1/learning/samples/{sid}",
            json={
                "profile_key": "BDT:500:2023",
                "authenticity": "bogus",
                "side": "front",
                "physical_note_id": "T-1",
                "serial": "",
                "note": "",
            },
        ).status_code
        == 400
    )

    settings = client.app.state.settings
    blob = Path(settings.evidence_dir) / sha[:2] / f"{sha}.bin"
    assert blob.exists()
    assert client.delete(f"/api/v1/learning/samples/{sid}").status_code == 204
    assert client.get(f"/api/v1/learning/samples/{sid}").status_code == 404
    assert client.delete(f"/api/v1/learning/samples/{sid}").status_code == 404
    assert not blob.exists()  # unreferenced image blob purged with the sample


def test_activation_check_and_checker_rollback(ops_client):
    import json
    from urllib.parse import quote

    from banknoteai.application.models import canonical_manifest_bytes
    from banknoteai.infrastructure.security.crypto import (
        generate_signing_keypair,
        sha256_hex,
        sign_bytes,
    )

    client = ops_client  # admin = maker
    maker_headers = dict(client.headers)
    key = generate_signing_keypair()
    client.app.state.settings.pinned_model_public_keys = [key.public_pem().decode()]
    created = client.post(
        "/api/v1/users/",
        json={
            "username": "checker2",
            "email": "checker2@example.test",
            "password": "checker2-pass-12345",
            "must_change_password": False,
            "role": "ADMIN",
        },
    )
    assert created.status_code == 201, created.text
    checker_token = client.post(
        "/api/v1/auth/login",
        json={"username": "checker2", "password": "checker2-pass-12345"},
    ).json()["access_token"]

    def register(version: str) -> str:
        artifact = f"artifact-v{version}".encode()
        manifest = {
            "name": "rb-test",
            "version": version,
            "kind": "classifier",
            "artifact_sha256": sha256_hex(artifact),
            "profile_key": "BDT:100:2023",
        }
        signature = sign_bytes(key.private_key_pem, canonical_manifest_bytes(manifest))
        r = client.post(
            "/api/v1/models/register?signature=" + quote(signature, safe=""),
            files={
                "manifest": ("manifest.json", json.dumps(manifest).encode(), "application/json"),
                "artifact": ("test.onnx", artifact, "application/octet-stream"),
            },
        )
        assert r.status_code == 201, r.text
        return r.json()["id"]

    def status_of(model_id: str) -> str:
        client.headers.update(maker_headers)
        models = client.get("/api/v1/models/").json()
        items = models.get("items", models) if isinstance(models, dict) else models
        return next(m["status"] for m in items if m["id"] == model_id)

    v1, v2 = register("1"), register("2")

    check1 = client.get(f"/api/v1/models/{v1}/activation-check")
    assert check1.status_code == 200, check1.text
    assert check1.json()["eligible"] is True
    assert any(c["name"] == "profile_binding" and c["ok"] for c in check1.json()["checks"])
    assert client.get("/api/v1/models/nope-id/activation-check").status_code == 404

    client.headers["Authorization"] = f"Bearer {checker_token}"
    assert client.post(f"/api/v1/models/activate/{v1}").json()["status"] == "ACTIVE"
    assert client.post(f"/api/v1/models/activate/{v2}").json()["status"] == "ACTIVE"
    assert status_of(v1) == "SUPERSEDED"
    active_check = client.get(f"/api/v1/models/{v2}/activation-check").json()
    assert active_check["eligible"] is False  # already active

    client.headers.update(maker_headers)
    proposed = client.post("/api/v1/models/rollback/classifier")
    assert proposed.status_code == 202, proposed.text
    assert proposed.json()["kind"] == "model.rollback"
    assert proposed.json()["payload"]["to_model_id"] == v1
    assert client.post("/api/v1/models/rollback/classifier").status_code == 400  # duplicate

    # The maker cannot approve their own rollback proposal.
    assert (
        client.post(
            f"/api/v1/approvals/{proposed.json()['id']}/decide",
            json={"approve": True, "comment": "self-approve attempt"},
        ).status_code
        == 400
    )

    client.headers["Authorization"] = f"Bearer {checker_token}"
    decided = client.post(
        f"/api/v1/approvals/{proposed.json()['id']}/decide",
        json={"approve": True, "comment": "rollback approved"},
    )
    assert decided.status_code == 200 and decided.json()["status"] == "APPROVED"
    assert status_of(v1) == "ACTIVE"
    assert status_of(v2) == "SUPERSEDED"  # consistent demotion, no one-off state

    # Ping-pong: rolling back again restores v2.
    client.headers.update(maker_headers)
    proposed2 = client.post("/api/v1/models/rollback/classifier")
    assert proposed2.status_code == 202, proposed2.text
    assert proposed2.json()["payload"]["to_model_id"] == v2
    client.headers["Authorization"] = f"Bearer {checker_token}"
    decided2 = client.post(
        f"/api/v1/approvals/{proposed2.json()['id']}/decide",
        json={"approve": True, "comment": "rollback back approved"},
    )
    assert decided2.status_code == 200
    assert status_of(v2) == "ACTIVE"


def test_registration_rejects_unregistered_profile_binding(ops_client):
    # Regression: models bound to a deleted/unknown profile (the old
    # INR-bound demos) must be refused at registration, and a BDT-bound
    # registration must pass the activation check end-to-end.
    import json
    from urllib.parse import quote

    from banknoteai.application.models import canonical_manifest_bytes
    from banknoteai.infrastructure.security.crypto import (
        generate_signing_keypair,
        sha256_hex,
        sign_bytes,
    )

    client = ops_client
    key = generate_signing_keypair()
    client.app.state.settings.pinned_model_public_keys = [key.public_pem().decode()]

    def register(profile_key: str, version: str):
        artifact = f"artifact-{version}".encode()
        manifest = {
            "name": "binding-test",
            "version": version,
            "kind": "classifier",
            "artifact_sha256": sha256_hex(artifact),
            "profile_key": profile_key,
        }
        signature = sign_bytes(key.private_key_pem, canonical_manifest_bytes(manifest))
        return client.post(
            "/api/v1/models/register?signature=" + quote(signature, safe=""),
            files={
                "manifest": ("manifest.json", json.dumps(manifest).encode(), "application/json"),
                "artifact": ("test.onnx", artifact, "application/octet-stream"),
            },
        )

    rejected = register("BDT:999:2099", "bad1")
    assert rejected.status_code == 400, rejected.text
    assert "BDT:999:2099" in rejected.text

    accepted = register("BDT:100:2023", "good1")
    assert accepted.status_code == 201, accepted.text
    check = client.get(f"/api/v1/models/{accepted.json()['id']}/activation-check")
    assert check.status_code == 200
    assert check.json()["eligible"] is True


def test_pipeline_denomination_classifier_task():
    import numpy as np

    from banknoteai.registry.loader import profile_from_dict
    from banknoteai.vision.pipeline import VisionPipeline
    from banknoteai.vision.templates import FileSystemTemplateRepository

    class FakeDenomRuntime:
        name = "fake-denomination:1"
        config = {"task": "denomination"}

        def __init__(self, prediction):
            self.prediction = prediction

        def classify(self, image):
            return dict(self.prediction)

        def score(self, image):
            return 0.0

    profile = profile_from_dict(
        {
            "schema_version": 1,
            "code": "BDT",
            "denomination": 100,
            "series": "2023",
            "features": [
                {
                    "id": "classifier.denomination",
                    "kind": "CLASSIFIER",
                    "mandatory": True,
                    "weight": 1.0,
                    "params": {"min_confidence": 0.6},
                }
            ],
        }
    )
    image = np.zeros((60, 120, 3), dtype=np.uint8)

    def evidence_for(prediction):
        pipeline = VisionPipeline(
            templates=FileSystemTemplateRepository("/nonexistent-templates"),
            enable_ocr=False,
            classifier=FakeDenomRuntime(prediction),
        )
        outcome = pipeline.verify(profile, image)
        return next(e for e in outcome.evidence if e.feature_id == "classifier.denomination")

    from banknoteai.domain.enums import EvidenceStatus

    matched = evidence_for({"100": 0.92, "500": 0.08})
    assert matched.status is EvidenceStatus.PASS
    assert "100" in matched.detail
    mismatched = evidence_for({"500": 0.95, "100": 0.05})
    assert mismatched.status is EvidenceStatus.FAIL
    uncertain = evidence_for({"100": 0.4, "500": 0.35, "50": 0.25})
    assert uncertain.status is EvidenceStatus.INCONCLUSIVE


def test_pipeline_authenticity_multiview_aggregation():
    import numpy as np

    from banknoteai.domain.enums import EvidenceStatus
    from banknoteai.registry.loader import profile_from_dict
    from banknoteai.vision.pipeline import VisionPipeline
    from banknoteai.vision.templates import FileSystemTemplateRepository

    class FakeAuthRuntime:
        name = "fake-authenticity:1"
        config = {"task": "authenticity"}

        def __init__(self, probs):
            self.probs = probs
            self.calls = 0

        def classify(self, image):
            p = self.probs[self.calls % len(self.probs)]
            self.calls += 1
            return {"genuine": 1.0 - p, "counterfeit": p}

        def score(self, image):
            return 0.0

    profile = profile_from_dict(
        {
            "schema_version": 1,
            "code": "BDT",
            "denomination": 500,
            "series": "2023",
            "features": [
                {
                    "id": "authenticity.multiview",
                    "kind": "AUTHENTICITY",
                    "mandatory": True,
                    "weight": 1.5,
                    "params": {
                        "min_views": 3,
                        "counterfeit_threshold": 0.8,
                        "genuine_threshold": 0.2,
                        "genuine_max_view": 0.4,
                    },
                }
            ],
        }
    )
    image = np.zeros((60, 120, 3), dtype=np.uint8)

    def evidence_for(probs, view_count=3):
        pipeline = VisionPipeline(
            templates=FileSystemTemplateRepository("/nonexistent-templates"),
            enable_ocr=False,
            authenticity=FakeAuthRuntime(probs),
        )
        outcome = pipeline.verify(profile, image, views=[image] * view_count)
        return next(e for e in outcome.evidence if e.feature_id == "authenticity.multiview")

    counterfeit = evidence_for([0.90, 0.85, 0.95])
    assert counterfeit.status is EvidenceStatus.FAIL
    assert counterfeit.metrics["mean_counterfeit"] == round((0.90 + 0.85 + 0.95) / 3, 6)

    genuine = evidence_for([0.05, 0.10, 0.15])
    assert genuine.status is EvidenceStatus.PASS

    ambiguous = evidence_for([0.55, 0.45, 0.50])
    assert ambiguous.status is EvidenceStatus.INCONCLUSIVE

    # A single sharply-counterfeit view must not be averaged into a PASS.
    mixed = evidence_for([0.95, 0.05, 0.05])
    assert mixed.status is EvidenceStatus.INCONCLUSIVE

    no_views = evidence_for([0.90], view_count=0)
    assert no_views.status is EvidenceStatus.UNAVAILABLE

    too_few = evidence_for([0.90], view_count=1)
    assert too_few.status is EvidenceStatus.INCONCLUSIVE
    assert "at least 3" in too_few.detail

    # A model trained on a subset of denominations must abstain elsewhere.
    class NarrowAuthRuntime(FakeAuthRuntime):
        denominations = {500}

    thousands = profile_from_dict(
        {
            "schema_version": 1,
            "code": "BDT",
            "denomination": 1000,
            "series": "2023",
            "features": [
                {
                    "id": "authenticity.multiview",
                    "kind": "AUTHENTICITY",
                    "mandatory": True,
                    "weight": 1.5,
                    "params": {"min_views": 1},
                }
            ],
        }
    )
    pipeline = VisionPipeline(
        templates=FileSystemTemplateRepository("/nonexistent-templates"),
        enable_ocr=False,
        authenticity=NarrowAuthRuntime([0.9]),
    )
    outcome = pipeline.verify(thousands, image, views=[image] * 3)
    evidence = next(e for e in outcome.evidence if e.feature_id == "authenticity.multiview")
    assert evidence.status is EvidenceStatus.UNAVAILABLE
    assert "abstains" in evidence.detail


def test_analyze_multiview_endpoint_stores_all_views(ops_client):
    client = ops_client
    files = [("files", (f"view{i}.png", _solid_png(), "image/png")) for i in range(1, 4)]
    response = client.post(
        "/api/v1/decisions/analyze-multiview?profile_key=BDT:500:2023", files=files
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["profile_key"] == "BDT:500:2023"
    assert len(body["evidence_refs"]) == 3
    assertion = {evidence["feature_id"]: evidence["status"] for evidence in body["evidence"]}
    assert "authenticity.multiview" in assertion
    # No authenticity model is registered in the test app, so the multi-view
    # feature must abstain rather than guess.
    assert assertion["authenticity.multiview"] == "UNAVAILABLE"

    too_many = client.post(
        "/api/v1/decisions/analyze-multiview?profile_key=BDT:500:2023", files=files * 3
    )
    assert too_many.status_code == 400


def test_model_delete_guards_and_purges(ops_client):
    import json
    from urllib.parse import quote

    from banknoteai.application.models import canonical_manifest_bytes
    from banknoteai.infrastructure.security.crypto import (
        generate_signing_keypair,
        sha256_hex,
        sign_bytes,
    )

    client = ops_client
    maker_headers = dict(client.headers)
    key = generate_signing_keypair()
    client.app.state.settings.pinned_model_public_keys = [key.public_pem().decode()]
    created = client.post(
        "/api/v1/users/",
        json={
            "username": "checker2",
            "email": "checker2@example.test",
            "password": "checker2-pass-12345",
            "must_change_password": False,
            "role": "ADMIN",
        },
    )
    assert created.status_code == 201, created.text
    checker_token = client.post(
        "/api/v1/auth/login",
        json={"username": "checker2", "password": "checker2-pass-12345"},
    ).json()["access_token"]

    def register(version: str) -> dict:
        artifact = f"delete-artifact-{version}".encode()
        manifest = {
            "name": "delete-test",
            "version": version,
            "kind": "classifier",
            "artifact_sha256": sha256_hex(artifact),
            "profile_key": "BDT:100:2023",
        }
        signature = sign_bytes(key.private_key_pem, canonical_manifest_bytes(manifest))
        r = client.post(
            "/api/v1/models/register?signature=" + quote(signature, safe=""),
            files={
                "manifest": ("manifest.json", json.dumps(manifest).encode(), "application/json"),
                "artifact": ("test.onnx", artifact, "application/octet-stream"),
            },
        )
        assert r.status_code == 201, r.text
        return r.json()

    v1, v2, v3 = register("v1"), register("v2"), register("v3")
    client.headers["Authorization"] = f"Bearer {checker_token}"
    assert client.post(f"/api/v1/models/activate/{v1['id']}").json()["status"] == "ACTIVE"
    assert client.post(f"/api/v1/models/activate/{v2['id']}").json()["status"] == "ACTIVE"

    client.headers.update(maker_headers)
    # Active model cannot be deleted; superseded v1 can (artifact purged).
    assert client.delete(f"/api/v1/models/{v2['id']}").status_code == 400
    assert client.delete(f"/api/v1/models/{v1['id']}").status_code == 204
    settings = client.app.state.settings
    assert not (Path(settings.models_dir) / v1["storage_key"]).exists()
    names = [(m["name"], m["version"]) for m in client.get("/api/v1/models/").json()]
    assert ("delete-test", "v1") not in names

    # Deleting a REGISTERED model also withdraws its pending activation.
    assert client.delete(f"/api/v1/models/{v3['id']}").status_code == 204
    approvals = client.get("/api/v1/approvals/").json()
    items = approvals.get("items", approvals) if isinstance(approvals, dict) else approvals
    assert not any(a.get("resource_id") == v3["id"] and a.get("status") == "PENDING" for a in items)
    assert client.delete(f"/api/v1/models/{v3['id']}").status_code == 404


def test_cron_job_edit_reset_delete_restore(ops_client):
    client = ops_client
    detail = client.get("/api/v1/system/jobs/folder-ingest")
    assert detail.status_code == 200, detail.text
    assert detail.json()["enabled"] is True
    assert detail.json()["interval_seconds"] == 3600  # fixture settings

    patched = client.patch("/api/v1/system/jobs/folder-ingest", json={"interval_seconds": 777})
    assert patched.status_code == 200, patched.text
    assert patched.json()["interval_seconds"] == 777
    assert (
        client.patch("/api/v1/system/jobs/folder-ingest", json={"interval_seconds": 1}).status_code
        == 400
    )
    assert client.patch("/api/v1/system/jobs/folder-ingest", json={}).status_code == 400

    factory = client.app.state.session_factory
    with factory() as session:
        row = session.scalar(
            select(JobSettingRecord).where(JobSettingRecord.name == "folder-ingest")
        )
        assert row is not None and row.interval_seconds == 777

    reset = client.post("/api/v1/system/jobs/folder-ingest/reset-stats")
    assert reset.status_code == 200, reset.text
    assert reset.json()["runs"] == 0 and reset.json()["last_result"] is None

    assert client.delete("/api/v1/system/jobs/folder-ingest").status_code == 204
    names = [j["name"] for j in client.get("/api/v1/system/jobs").json()]
    assert "folder-ingest" not in names
    assert client.get("/api/v1/system/jobs/folder-ingest").status_code == 404
    deleted = client.get("/api/v1/system/jobs/deleted").json()["deleted"]
    assert "folder-ingest" in [d["name"] for d in deleted]

    restored = client.post("/api/v1/system/jobs/folder-ingest/restore")
    assert restored.status_code == 200, restored.text
    assert restored.json()["enabled"] is True
    assert restored.json()["interval_seconds"] == 777  # persisted interval re-applied
    names = [j["name"] for j in client.get("/api/v1/system/jobs").json()]
    assert "folder-ingest" in names


def _draft_profile(denomination: int, notes: str = "cert draft") -> dict:
    return {
        "schema_version": 1,
        "code": "BDT",
        "denomination": denomination,
        "series": "2023",
        "profile_version": "0.1.0",
        "template_bundle": f"bdt_{denomination}_2023",
        "canonical_size": [1167, 519],
        "required_channels": ["RGB_FRONT"],
        "enabled": True,
        "notes": notes,
        "policy": {
            "policy_version": f"bdt-{denomination}-2023/0.1.0",
            "pass_threshold": 0.8,
            "review_threshold": 0.55,
            "missing_evidence_outcome": "REVIEW",
        },
        "features": [
            {
                "id": "classifier.denomination",
                "label": "Denomination / series classifier",
                "kind": "CLASSIFIER",
                "mandatory": True,
                "weight": 1.0,
                "params": {"min_confidence": 0.6},
            }
        ],
    }


def test_approval_view_edit_delete(ops_client):
    client = ops_client  # admin is the maker
    admin_headers = dict(client.headers)
    prop = client.post("/api/v1/registry/profiles/propose", json=_draft_profile(250))
    assert prop.status_code == 202, prop.text
    approval_id = prop.json()["id"]

    got = client.get(f"/api/v1/approvals/{approval_id}")
    assert got.status_code == 200
    assert got.json()["payload"]["profile"]["denomination"] == 250
    checksum_before = got.json()["payload"]["checksum"]

    # Checker account (distinct ADMIN) may view but never edit the maker's request.
    created = client.post(
        "/api/v1/users/",
        json={
            "username": "checker2",
            "email": "checker2@example.test",
            "password": "checker2-pass-12345",
            "must_change_password": False,
            "role": "ADMIN",
        },
    )
    assert created.status_code == 201, created.text
    checker_token = client.post(
        "/api/v1/auth/login",
        json={"username": "checker2", "password": "checker2-pass-12345"},
    ).json()["access_token"]
    client.headers["Authorization"] = f"Bearer {checker_token}"
    edited = _draft_profile(250, notes="checker must not edit this")
    assert (
        client.patch(
            f"/api/v1/approvals/{approval_id}", json={"payload": {"profile": edited}}
        ).status_code
        == 403
    )
    client.headers.update(admin_headers)

    # Maker edit with an invalid profile is rejected; a valid edit re-checksums.
    assert (
        client.patch(
            f"/api/v1/approvals/{approval_id}",
            json={"payload": {"profile": {"code": "BDT"}}},
        ).status_code
        == 400
    )
    edited = _draft_profile(250, notes="edited by maker")
    patched = client.patch(
        f"/api/v1/approvals/{approval_id}", json={"payload": {"profile": edited}}
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["payload"]["profile"]["notes"] == "edited by maker"
    assert patched.json()["payload"]["checksum"] != checksum_before

    # Maker withdraws (deletes) the pending request; it is gone afterwards.
    assert client.delete(f"/api/v1/approvals/{approval_id}").status_code == 204
    assert client.get(f"/api/v1/approvals/{approval_id}").status_code == 404

    # Decided requests are immutable: propose, approve, then delete must fail.
    prop2 = client.post("/api/v1/registry/profiles/propose", json=_draft_profile(251))
    assert prop2.status_code == 202, prop2.text
    approval2_id = prop2.json()["id"]
    client.headers["Authorization"] = f"Bearer {checker_token}"
    decided = client.post(
        f"/api/v1/approvals/{approval2_id}/decide",
        json={"approve": True, "comment": "cert approval"},
    )
    assert decided.status_code == 200 and decided.json()["status"] == "APPROVED"
    client.headers.update(admin_headers)
    assert client.delete(f"/api/v1/approvals/{approval2_id}").status_code == 400
