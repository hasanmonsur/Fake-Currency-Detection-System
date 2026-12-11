def bootstrap(client):
    response = client.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "admin",
            "email": "admin@example.test",
            "password": "test-password-123",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def login(client):
    response = client.post(
        "/api/v1/auth/login",
        json={
            "username": "admin",
            "password": "test-password-123",
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_bootstrap_login_refresh_and_revocation(client):
    bootstrap(client)
    again = client.post(
        "/api/v1/auth/bootstrap",
        json={
            "username": "intruder",
            "email": "bad@example.test",
            "password": "test-password-456",
        },
    )
    assert again.status_code == 409
    pair = login(client)
    client.headers["Authorization"] = "Bearer " + pair["access_token"]
    assert client.get("/api/v1/auth/me").json()["username"] == "admin"
    refreshed = client.post("/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]})
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["user"]["role"] == "ADMIN"
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]}
        ).status_code
        == 401
    )
    new_token = refreshed.json()["refresh_token"]
    assert client.post("/api/v1/auth/logout", json={"refresh_token": new_token}).status_code == 204
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": new_token}).status_code == 401


def test_dashboard_upload_bounds_and_unconfigured_sync(client):
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/decisions/dashboard").status_code == 401
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    assert client.get("/api/v1/decisions/dashboard").status_code == 200
    response = client.post(
        "/api/v1/decisions/analyze?profile_key=UNKNOWN",
        files={"file": ("huge.png", b"a" * 1025, "image/png")},
    )
    assert response.status_code == 413, response.text
    response = client.post(
        "/api/v1/decisions/analyze?profile_key=UNKNOWN",
        files={"file": ("bad.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400, response.text
    assert client.post("/api/v1/sync/flush").status_code == 503
    assert client.get("/api/v1/audit/verify").json()["ok"] is True


def test_device_enrolment_status_and_authentication(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    response = client.post("/api/v1/devices/", json={"name": "Scanner", "serial_number": "TEST-1"})
    assert response.status_code == 201, response.text
    device = response.json()
    assert (
        client.post(
            "/api/v1/devices/authenticate",
            json={"device_id": device["id"], "api_key": device["key_hash"]},
        ).status_code
        == 200
    )
    response = client.patch(f"/api/v1/devices/{device['id']}/status", json={"status": "ERROR"})
    assert response.status_code == 200, response.text
    assert (
        client.post(
            "/api/v1/devices/authenticate",
            json={"device_id": device["id"], "api_key": device["key_hash"]},
        ).status_code
        == 401
    )


def test_openapi_auth_and_host_validation(client):
    schema = client.get("/openapi.json").json()
    assert not schema["paths"]["/api/v1/auth/login"]["post"].get("security")
    assert schema["paths"]["/api/v1/auth/me"]["get"]["security"]
    assert client.get("/health", headers={"Host": "attacker.invalid"}).status_code == 400


def _solid_png(client_max_bytes=1024):
    import cv2
    import numpy as np

    ok, encoded = cv2.imencode(".png", np.zeros((32, 64, 3), dtype=np.uint8))
    assert ok
    data = encoded.tobytes()
    assert len(data) <= client_max_bytes, len(data)
    return data


def test_decision_replay_matches_and_detects_tampering(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    created = client.post(
        "/api/v1/decisions/analyze?profile_key=BDT:500:2023",
        files={"file": ("note.png", _solid_png(), "image/png")},
    )
    assert created.status_code == 201, created.text
    decision = created.json()
    assert decision["result"] != "PASS"  # screening build can never authenticate

    replay = client.get(f"/api/v1/decisions/{decision['id']}/replay")
    assert replay.status_code == 200, replay.text
    body = replay.json()
    assert body["replayable"] is True
    assert body["matches"] is True
    assert body["replayed_result"] == decision["result"]

    # Tampering with the stored score must be detected by replay.
    factory = client.app.state.session_factory
    with factory() as session:
        from banknoteai.infrastructure.db.models import DecisionRecord

        record = session.get(DecisionRecord, decision["id"])
        record.evidence_score = 0.123456
        session.commit()
    tampered = client.get(f"/api/v1/decisions/{decision['id']}/replay").json()
    assert tampered["matches"] is False
    assert tampered["stored_evidence_score"] == 0.123456


def test_legacy_decision_without_context_is_not_replayable(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    admin_id = client.get("/api/v1/auth/me").json()["id"]
    factory = client.app.state.session_factory
    with factory() as session:
        from banknoteai.infrastructure.db.models import DecisionRecord

        record = DecisionRecord(
            operator_id=admin_id,
            profile_key="BDT:500:2023",
            profile_version="0.1.0",
            result="REVIEW",
            evidence_score=0.5,
            policy_version="bdt-500-2023/0.1.0",
            reasons=[{"code": "MANDATORY_EVIDENCE_MISSING"}],
            evidence=[],
            quality={},
            context={},
            evidence_refs=[],
        )
        session.add(record)
        session.flush()
        legacy_id = record.id
        session.commit()
    body = client.get(f"/api/v1/decisions/{legacy_id}/replay").json()
    assert body["replayable"] is False
    assert body["matches"] is None


def test_decision_response_exposes_routing_context(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    admin_id = client.get("/api/v1/auth/me").json()["id"]
    factory = client.app.state.session_factory
    routing = {
        "profile_key": "BDT:500:2023",
        "detected_currency": "BDT",
        "detected_denomination": 500,
        "basis": "exact",
        "confidence": 1.0,
        "signals": ["word:টাকা", "denomination:500"],
    }
    with factory() as session:
        from banknoteai.infrastructure.db.models import DecisionRecord

        record = DecisionRecord(
            operator_id=admin_id,
            profile_key="BDT:500:2023",
            profile_version="0.1.0",
            result="REVIEW",
            evidence_score=0.5,
            policy_version="bdt-500-2023/0.1.0",
            reasons=[{"code": "MANDATORY_EVIDENCE_MISSING"}],
            evidence=[],
            quality={},
            context={"routing": routing},
            evidence_refs=[],
        )
        session.add(record)
        session.flush()
        decision_id = record.id
        session.commit()
    body = client.get(f"/api/v1/decisions/{decision_id}").json()
    assert body["routing"] == routing


def test_dead_letter_listing_and_requeue(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    created = client.post(
        "/api/v1/decisions/analyze?profile_key=UNKNOWN",
        files={"file": ("note.png", _solid_png(), "image/png")},
    )
    assert created.status_code == 201, created.text

    factory = client.app.state.session_factory
    with factory() as session:
        from sqlalchemy import select

        from banknoteai.infrastructure.db.models import OutboxMessage

        message = session.scalars(select(OutboxMessage)).first()
        assert message is not None and message.status == "PENDING"
        message.status = "DEAD"
        message.attempts = 12
        message.last_error = "central unreachable"
        session.commit()
        message_id = message.id

    listed = client.get("/api/v1/sync/dead-letter")
    assert listed.status_code == 200, listed.text
    items = listed.json()["items"]
    assert [item["id"] for item in items] == [message_id]
    assert items[0]["status"] == "DEAD"
    assert items[0]["last_error"] == "central unreachable"
    assert "payload" not in items[0]

    requeued = client.post(f"/api/v1/sync/dead-letter/{message_id}/requeue")
    assert requeued.status_code == 200, requeued.text
    assert requeued.json()["status"] == "PENDING"
    assert requeued.json()["attempts"] == 0

    again = client.post(f"/api/v1/sync/dead-letter/{message_id}/requeue")
    assert again.status_code == 400, again.text


def test_login_lockout_after_repeated_failures(client):
    bootstrap(client)
    for _ in range(5):
        response = client.post(
            "/api/v1/auth/login", json={"username": "admin", "password": "wrong-password-1"}
        )
        assert response.status_code == 401
    # Even the correct password is refused while locked (no oracle about which check failed).
    locked = client.post(
        "/api/v1/auth/login", json={"username": "admin", "password": "test-password-123"}
    )
    assert locked.status_code == 401

    from datetime import UTC, datetime, timedelta

    from sqlalchemy import update

    from banknoteai.infrastructure.db.models import AuditEvent

    factory = client.app.state.session_factory
    with factory() as session:
        session.execute(
            update(AuditEvent)
            .where(AuditEvent.action == "auth.login_failed")
            .values(occurred_at=datetime.now(UTC) - timedelta(minutes=16))
        )
        session.commit()
    unlocked = client.post(
        "/api/v1/auth/login", json={"username": "admin", "password": "test-password-123"}
    )
    assert unlocked.status_code == 200, unlocked.text


def test_decisions_csv_export_is_audited(client):
    assert client.get("/health").json()["database"] == "ok"
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    created = client.post(
        "/api/v1/decisions/analyze?profile_key=UNKNOWN",
        files={"file": ("note.png", _solid_png(), "image/png")},
    )
    assert created.status_code == 201, created.text

    exported = client.get("/api/v1/decisions/export.csv")
    assert exported.status_code == 200, exported.text
    assert exported.headers["content-type"].startswith("text/csv")
    lines = exported.text.strip().splitlines()
    assert lines[0].startswith("id,created_at,profile_key")
    assert len(lines) == 2
    assert "UNSUPPORTED" in lines[1]

    filtered = client.get("/api/v1/decisions/export.csv?result=PASS")
    assert len(filtered.text.strip().splitlines()) == 1  # header only

    assert client.get("/api/v1/audit/verify").json()["ok"] is True


def test_decision_image_endpoint_serves_retained_note(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    created = client.post(
        "/api/v1/decisions/analyze?profile_key=UNKNOWN",
        files={"file": ("note.png", _solid_png(), "image/png")},
    )
    assert created.status_code == 201, created.text
    decision_id = created.json()["id"]

    image = client.get(f"/api/v1/decisions/{decision_id}/image")
    assert image.status_code == 200, image.text
    assert image.headers["content-type"] == "image/png"
    assert image.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get("/api/v1/decisions/does-not-exist/image").status_code == 404


def test_profile_enable_disable_toggle(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    keys = [p["key"] for p in client.get("/api/v1/registry/profiles").json()]
    assert "BDT:100:2023" in keys  # bundled BDT scaffold profile

    disabled = client.patch(
        "/api/v1/registry/profiles/BDT:100:2023/enabled", json={"enabled": False}
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()["enabled"] is False
    keys_after = [p["key"] for p in client.get("/api/v1/registry/profiles").json()]
    assert "BDT:100:2023" not in keys_after

    enabled = client.patch("/api/v1/registry/profiles/BDT:100:2023/enabled", json={"enabled": True})
    assert enabled.status_code == 200, enabled.text
    assert enabled.json()["enabled"] is True
    assert "BDT:100:2023" in [p["key"] for p in client.get("/api/v1/registry/profiles").json()]

    assert (
        client.patch(
            "/api/v1/registry/profiles/NOPE:1:X/enabled", json={"enabled": True}
        ).status_code
        == 404
    )
    assert client.get("/api/v1/audit/verify").json()["ok"] is True


def test_profile_delete_is_permanent_and_audited(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]

    # Legacy seeded payloads may lack schema_version; deletion must still work.
    factory = client.app.state.session_factory
    with factory() as session:
        from banknoteai.infrastructure.db.models import CurrencyProfileRecord

        record = session.query(CurrencyProfileRecord).filter_by(key="BDT:1000:2023").one()
        payload = dict(record.payload)
        payload.pop("schema_version", None)
        record.payload = payload
        session.commit()

    deleted = client.delete("/api/v1/registry/profiles/BDT:1000:2023")
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["key"] == "BDT:1000:2023"
    assert deleted.json()["enabled"] is False

    assert client.get("/api/v1/registry/profiles/BDT:1000:2023").status_code == 404
    keys = [p["key"] for p in client.get("/api/v1/registry/profiles").json()]
    assert "BDT:1000:2023" not in keys
    assert client.delete("/api/v1/registry/profiles/BDT:1000:2023").status_code == 404
    assert client.get("/api/v1/audit/verify").json()["ok"] is True
