import json
from urllib.parse import quote

from test_api import bootstrap, login

from banknoteai.application.models import canonical_manifest_bytes
from banknoteai.application.sync import SyncService
from banknoteai.infrastructure.db.models import OutboxMessage
from banknoteai.infrastructure.db.uow import SqlUnitOfWork
from banknoteai.infrastructure.security.crypto import (
    generate_signing_keypair,
    sha256_hex,
    sign_bytes,
)


def authenticated(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]


def test_sync_receiver_idempotency(client):
    authenticated(client)
    payload = {"type": "decision.created", "decision_id": "test"}
    headers = {"Idempotency-Key": "test:1"}
    first = client.post("/api/v1/sync/events", json=payload, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["duplicate"] is False
    assert (
        client.post("/api/v1/sync/events", json=payload, headers=headers).json()["duplicate"]
        is True
    )
    assert (
        client.post("/api/v1/sync/events", json={"different": True}, headers=headers).status_code
        == 409
    )
    assert client.get("/api/v1/audit/verify").json()["ok"]


def test_failed_sync_preserves_outbox_until_ack(client):
    factory = client.app.state.session_factory
    with SqlUnitOfWork(factory) as uow:
        row = uow.outbox.add(
            aggregate_type="test", aggregate_id="1", idempotency_key="retry:1", payload={"x": 1}
        )
        mid = row.id
    service = SyncService(lambda: SqlUnitOfWork(factory))

    class Offline:
        def publish(self, payload, *, idempotency_key):
            raise ConnectionError("test offline")

    class Receiver:
        def publish(self, payload, *, idempotency_key):
            assert payload == {"x": 1}
            assert idempotency_key == "retry:1"

    assert service.flush(Offline()) == {"published": 0, "failed": 1}
    with factory() as session:
        row = session.get(OutboxMessage, mid)
        assert row.status == "FAILED" and row.attempts == 1
        row.next_attempt_at = None
        session.commit()
    assert service.flush(Receiver()) == {"published": 1, "failed": 0}
    assert service.flush(Receiver()) == {"published": 0, "failed": 0}


def test_signed_model_registration_requires_distinct_checker(client):
    authenticated(client)
    key = generate_signing_keypair()
    client.app.state.settings.pinned_model_public_keys = [key.public_pem().decode()]
    client.post(
        "/api/v1/users/",
        json={
            "username": "checker",
            "email": "checker@example.test",
            "password": "checker-password-123",
            "must_change_password": False,
            "role": "ADMIN",
        },
    ).raise_for_status()
    # Arbitrary bytes test the signed-artifact lifecycle, not model inference/accuracy.
    artifact = b"unit-test-artifact-not-a-trained-model"
    manifest = {
        "name": "test-lifecycle",
        "version": "1",
        "kind": "classifier",
        "artifact_sha256": sha256_hex(artifact),
    }
    signature = sign_bytes(key.private_key_pem, canonical_manifest_bytes(manifest))
    files = {
        "manifest": ("manifest.json", json.dumps(manifest).encode(), "application/json"),
        "artifact": ("test.onnx", artifact, "application/octet-stream"),
    }
    response = client.post(
        "/api/v1/models/register?signature=" + quote(signature, safe=""), files=files
    )
    assert response.status_code == 201, response.text
    mid = response.json()["id"]
    assert client.post(f"/api/v1/models/activate/{mid}").status_code == 400
    token = client.post(
        "/api/v1/auth/login", json={"username": "checker", "password": "checker-password-123"}
    ).json()["access_token"]
    client.headers["Authorization"] = "Bearer " + token
    response = client.post(f"/api/v1/models/activate/{mid}")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "ACTIVE"
    assert client.get("/api/v1/audit/verify").json()["ok"]


def test_model_suspend_and_reactivation_lifecycle(client):
    authenticated(client)
    key = generate_signing_keypair()
    client.app.state.settings.pinned_model_public_keys = [key.public_pem().decode()]
    client.post(
        "/api/v1/users/",
        json={
            "username": "checker",
            "email": "checker@example.test",
            "password": "checker-password-123",
            "must_change_password": False,
            "role": "ADMIN",
        },
    ).raise_for_status()
    artifact = b"unit-test-artifact-not-a-trained-model"
    manifest = {
        "name": "test-suspendable",
        "version": "1",
        "kind": "classifier",
        "artifact_sha256": sha256_hex(artifact),
    }
    signature = sign_bytes(key.private_key_pem, canonical_manifest_bytes(manifest))
    files = {
        "manifest": ("manifest.json", json.dumps(manifest).encode(), "application/json"),
        "artifact": ("test.onnx", artifact, "application/octet-stream"),
    }
    created = client.post(
        "/api/v1/models/register?signature=" + quote(signature, safe=""), files=files
    )
    assert created.status_code == 201, created.text
    mid = created.json()["id"]

    checker_token = client.post(
        "/api/v1/auth/login", json={"username": "checker", "password": "checker-password-123"}
    ).json()["access_token"]
    maker_headers = dict(client.headers)
    client.headers["Authorization"] = f"Bearer {checker_token}"
    assert client.post(f"/api/v1/models/activate/{mid}").json()["status"] == "ACTIVE"

    # Maker (admin) suspends immediately; suspending again is rejected.
    client.headers.update(maker_headers)
    suspended = client.post(f"/api/v1/models/{mid}/suspend")
    assert suspended.status_code == 200, suspended.text
    assert suspended.json()["status"] == "SUSPENDED"
    assert client.post(f"/api/v1/models/{mid}/suspend").status_code == 400
    assert client.get("/api/v1/models/active/classifier").json() is None

    # Maker proposes reactivation; the maker cannot approve their own proposal.
    proposed = client.post(f"/api/v1/models/{mid}/propose-activation")
    assert proposed.status_code == 202, proposed.text
    assert client.post(f"/api/v1/models/activate/{mid}").status_code == 400
    duplicate = client.post(f"/api/v1/models/{mid}/propose-activation")
    assert duplicate.status_code == 400

    # Checker approves -> ACTIVE again; full chain still verifies.
    client.headers["Authorization"] = f"Bearer {checker_token}"
    reactivated = client.post(f"/api/v1/models/activate/{mid}")
    assert reactivated.status_code == 200, reactivated.text
    assert reactivated.json()["status"] == "ACTIVE"
    assert client.get("/api/v1/audit/verify").json()["ok"]
