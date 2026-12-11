import cv2
import numpy as np
import pytest
from test_api import bootstrap, login

from banknoteai.infrastructure.db.models import CurrencyProfileRecord, User
from banknoteai.infrastructure.registry_provider import DbProfileProvider
from banknoteai.infrastructure.security.crypto import AesGcmCipher, CryptoError
from banknoteai.infrastructure.storage.evidence import EncryptedEvidenceStore, ModelBundleStore


def signed_in(client):
    user = bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    return user


def test_maker_checker_registry_disable_and_audit(client):
    signed_in(client)
    response = client.post(
        "/api/v1/users/",
        json={
            "username": "checker",
            "email": "checker@example.test",
            "password": "checker-password-123",
            "must_change_password": False,
            "role": "ADMIN",
        },
    )
    assert response.status_code == 201, response.text
    profile = client.get("/api/v1/registry/profiles/INR:500:2016").json()
    profile["enabled"] = False
    profile["profile_version"] = "test-disabled"
    proposed = client.post("/api/v1/registry/profiles/propose", json=profile)
    assert proposed.status_code == 202, proposed.text
    aid = proposed.json()["id"]
    assert client.post(f"/api/v1/approvals/{aid}/decide", json={"approve": True}).status_code == 400
    pair = client.post(
        "/api/v1/auth/login", json={"username": "checker", "password": "checker-password-123"}
    ).json()
    client.headers["Authorization"] = "Bearer " + pair["access_token"]
    approved = client.post(f"/api/v1/approvals/{aid}/decide", json={"approve": True})
    assert approved.status_code == 200, approved.text
    assert approved.json()["status"] == "APPROVED"
    assert client.get("/api/v1/registry/profiles/INR:500:2016").status_code == 404
    assert client.post(f"/api/v1/approvals/{aid}/decide", json={"approve": True}).status_code == 400
    assert client.get("/api/v1/audit/verify").json()["ok"]


def test_operator_diagnostics_and_live_account_state(client):
    signed_in(client)
    user = client.post(
        "/api/v1/users/",
        json={
            "username": "operator",
            "email": "operator@example.test",
            "password": "operator-password-123",
            "must_change_password": False,
            "role": "OPERATOR",
        },
    ).json()
    pair = client.post(
        "/api/v1/auth/login", json={"username": "operator", "password": "operator-password-123"}
    ).json()
    client.headers["Authorization"] = "Bearer " + pair["access_token"]
    assert client.get("/api/v1/decisions/dashboard").status_code == 403
    assert client.get("/api/v1/registry/profiles/INR:500:2016").status_code == 403
    assert client.get("/api/v1/approvals/").status_code == 403
    assert client.get("/api/v1/users/").status_code == 403
    with client.app.state.session_factory() as session:
        session.get(User, user["id"]).active = False
        session.commit()
    assert client.get("/api/v1/auth/me").status_code == 401


def test_capture_device_channel_gates(client):
    signed_in(client)
    device = client.post(
        "/api/v1/devices/", json={"name": "Capture", "serial_number": "CAP-1"}
    ).json()
    started = client.post(
        "/api/v1/captures/",
        json={"device_id": device["id"], "profile_key": "INR:500:2016"},
        headers={"X-Device-Key": device["key_hash"]},
    )
    assert started.status_code == 201, started.text
    sid = started.json()["id"]
    assert client.post(f"/api/v1/captures/{sid}/complete").status_code == 400
    assert client.post(f"/api/v1/captures/{sid}/analyze").status_code == 400
    _, png = cv2.imencode(".png", np.zeros((20, 40, 3), dtype=np.uint8))
    uploaded = client.post(
        f"/api/v1/captures/{sid}/frames?channel=RGB_FRONT",
        files={"file": ("test.png", png.tobytes(), "image/png")},
    )
    assert uploaded.status_code == 201, uploaded.text
    assert client.post(f"/api/v1/captures/{sid}/complete").status_code == 200
    assert client.post(f"/api/v1/captures/{sid}/complete").status_code == 400


def test_all_disabled_registry_never_falls_back(client):
    signed_in(client)
    factory = client.app.state.session_factory
    with factory() as session:
        for row in session.query(CurrencyProfileRecord):
            row.enabled = False
        session.commit()
    provider = DbProfileProvider(factory, client.app.state.settings.registry_dir)
    assert provider.list() == []
    assert provider.get("INR:500:2016") is None


def test_evidence_tampering_and_path_escape(tmp_path):
    store = EncryptedEvidenceStore(tmp_path / "evidence", AesGcmCipher("test-key"))
    obj = store.put(b"observed capture")
    assert store.get(obj.storage_key, expected_sha256=obj.sha256) == b"observed capture"
    path = store.root / obj.storage_key
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(CryptoError):
        store.get(obj.storage_key, expected_sha256=obj.sha256)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"private")
    for storage in (store, ModelBundleStore(tmp_path / "models")):
        with pytest.raises(ValueError):
            storage.get("../outside.txt")
