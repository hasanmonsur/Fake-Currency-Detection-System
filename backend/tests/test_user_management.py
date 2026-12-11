import json

import cv2
import numpy as np
import pytest
from test_api import bootstrap, login

from banknoteai.infrastructure.db.models import AuditEvent, User
from banknoteai.infrastructure.security.jwt import JwtIssuer
from banknoteai.infrastructure.security.rbac import permissions_for

PASSWORD = "account-test-password-123"


def admin_session(client):
    admin = bootstrap(client)
    pair = login(client)
    client.headers["Authorization"] = "Bearer " + pair["access_token"]
    return admin, pair


def create_account(client, username="staff", role="OPERATOR", *, force=False):
    result = client.post(
        "/api/v1/users/",
        json={
            "username": username,
            "email": f"{username}@example.test",
            "password": PASSWORD,
            "role": role,
            "must_change_password": force,
        },
    )
    assert result.status_code == 201, result.text
    return result.json()


def account_login(client, username="staff", password=PASSWORD):
    result = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert result.status_code == 200, result.text
    return result.json()


def headers(pair):
    return {"Authorization": "Bearer " + pair["access_token"]}


@pytest.mark.parametrize("role", ["ADMIN", "SUPERVISOR", "AUDITOR", "OPERATOR", "SERVICE"])
def test_read_permission_matrix_and_current_user_permissions(client, role):
    admin_session(client)
    if role != "ADMIN":
        user = create_account(client, role=role)
        client.headers.update(headers(account_login(client, user["username"])))
    matrix = {
        "/api/v1/users/": {"ADMIN"},
        "/api/v1/users/roles": {"ADMIN"},
        "/api/v1/decisions/dashboard": {"ADMIN", "SUPERVISOR", "AUDITOR"},
        "/api/v1/decisions/": {"ADMIN", "SUPERVISOR", "AUDITOR", "OPERATOR", "SERVICE"},
        "/api/v1/registry/profiles": {"ADMIN", "SUPERVISOR", "AUDITOR", "OPERATOR", "SERVICE"},
        "/api/v1/registry/profiles/BDT:100:2023": {"ADMIN", "SUPERVISOR", "AUDITOR"},
        "/api/v1/audit/": {"ADMIN", "SUPERVISOR", "AUDITOR"},
        "/api/v1/audit/verify": {"ADMIN", "AUDITOR"},
        "/api/v1/approvals/": {"ADMIN", "AUDITOR"},
        "/api/v1/devices/": {"ADMIN", "SUPERVISOR", "AUDITOR", "OPERATOR", "SERVICE"},
        "/api/v1/models/": {"ADMIN", "SUPERVISOR", "AUDITOR", "OPERATOR", "SERVICE"},
    }
    for path, allowed in matrix.items():
        response = client.get(path)
        assert response.status_code == (200 if role in allowed else 403), (
            role,
            path,
            response.text,
        )
    me = client.get("/api/v1/auth/me").json()
    assert me["role"] == role
    assert me["permissions"] == sorted(str(p) for p in permissions_for(role))
    if role == "ADMIN":
        catalogue = client.get("/api/v1/users/roles").json()
        assert len(catalogue) == 5
        assert next(r["permissions"] for r in catalogue if r["name"] == role) == me["permissions"]


@pytest.mark.parametrize("role", ["ADMIN", "SUPERVISOR", "AUDITOR", "OPERATOR", "SERVICE"])
def test_mutation_permission_matrix_including_capture_lifecycle(client, role):
    admin_session(client)
    if role != "ADMIN":
        user = create_account(client, role=role)
        client.headers.update(headers(account_login(client, user["username"])))
    can_capture = role in {"ADMIN", "SUPERVISOR", "OPERATOR", "SERVICE"}
    _, encoded = cv2.imencode(".png", np.zeros((20, 40, 3), dtype=np.uint8))
    files = {"file": ("fixture.png", encoded.tobytes(), "image/png")}
    analyzed = client.post("/api/v1/decisions/analyze?profile_key=UNKNOWN", files=files)
    assert analyzed.status_code == (201 if can_capture else 403)
    frame = client.post("/api/v1/captures/unknown/frames?channel=RGB_FRONT", files=files)
    assert frame.status_code == (400 if can_capture else 403)
    for action in ("complete", "analyze"):
        result = client.post(f"/api/v1/captures/unknown/{action}")
        assert result.status_code == (400 if can_capture else 403)
    review = client.post(
        "/api/v1/review/unknown", json={"outcome": "ESCALATED_TO_BRANCH", "comment": "Test review"}
    )
    assert review.status_code == (400 if role in {"ADMIN", "SUPERVISOR"} else 403)
    created = client.post(
        "/api/v1/users/",
        json={"username": "another", "email": "another@example.test", "password": PASSWORD},
    )
    assert created.status_code == (201 if role == "ADMIN" else 403)
    changed = client.patch("/api/v1/users/unknown", json={"active": False})
    assert changed.status_code == (404 if role == "ADMIN" else 403)
    for action, payload in (("password", {"password": PASSWORD}), ("revoke-sessions", {})):
        response = client.post(f"/api/v1/users/unknown/{action}", json=payload)
        assert response.status_code == (404 if role == "ADMIN" else 403)
    enrolled = client.post(
        "/api/v1/devices/", json={"name": "Matrix device", "serial_number": "MATRIX-1"}
    )
    assert enrolled.status_code == (201 if role in {"ADMIN", "SUPERVISOR"} else 403)
    synced = client.post("/api/v1/sync/flush")
    assert synced.status_code == (503 if role in {"ADMIN", "SERVICE"} else 403)


def test_directory_filters_pagination_validation_and_secret_redaction(client):
    admin_session(client)
    staff = create_account(client, username="Staff")
    assert staff["username"] == "staff"
    create_account(client, username="reviewer", role="SUPERVISOR")
    client.patch(f"/api/v1/users/{staff['id']}", json={"active": False}).raise_for_status()
    response = client.get(
        "/api/v1/users/", params={"search": "STAFF", "active": False, "role": "OPERATOR"}
    ).json()
    assert response["total"] == 1 and response["items"][0]["id"] == staff["id"]
    page = client.get("/api/v1/users/?limit=1&offset=1").json()
    assert page["total"] == 3 and len(page["items"]) == 1
    assert client.get("/api/v1/users/?search=%25").json()["total"] == 0
    duplicate = client.post(
        "/api/v1/users/",
        json={"username": "STAFF", "email": "new@example.test", "password": PASSWORD},
    )
    assert duplicate.status_code == 409
    duplicate = client.post(
        "/api/v1/users/",
        json={"username": "unique", "email": "STAFF@example.test", "password": PASSWORD},
    )
    assert duplicate.status_code == 409
    assert client.patch(f"/api/v1/users/{staff['id']}", json={"active": None}).status_code == 422
    assert client.patch(f"/api/v1/users/{staff['id']}", json={"auth_version": 0}).status_code == 422
    assert client.patch(f"/api/v1/users/{staff['id']}", json={"role": "OWNER"}).status_code == 422
    assert (
        client.post(
            "/api/v1/users/", json={"username": "bad name", "email": "invalid", "password": "short"}
        ).status_code
        == 422
    )
    serialized = json.dumps(client.get("/api/v1/users/").json())
    assert (
        "password_hash" not in serialized
        and "auth_version" not in serialized
        and PASSWORD not in serialized
    )


def test_role_change_revokes_access_and_refresh_and_cannot_trust_token_role(client):
    admin_session(client)
    user = create_account(client)
    pair = account_login(client)
    issuer = JwtIssuer(client.app.state.settings)
    forged_role, _, _ = issuer.issue_access(
        user_id=user["id"], username="staff", role="ADMIN", permissions=["user:manage"]
    )
    assert (
        client.get("/api/v1/users/", headers={"Authorization": "Bearer " + forged_role}).status_code
        == 403
    )
    changed = client.patch(f"/api/v1/users/{user['id']}", json={"role": "AUDITOR"})
    assert changed.status_code == 200, changed.text
    assert client.get("/api/v1/auth/me", headers=headers(pair)).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]}
        ).status_code
        == 401
    )
    new_pair = account_login(client)
    assert new_pair["user"]["role"] == "AUDITOR"
    assert client.get("/api/v1/audit/", headers=headers(new_pair)).status_code == 200


def test_deactivation_reactivation_and_revoke_sessions(client):
    admin_session(client)
    user = create_account(client)
    pair = account_login(client)
    assert client.patch(f"/api/v1/users/{user['id']}", json={"active": False}).status_code == 200
    assert client.get("/api/v1/auth/me", headers=headers(pair)).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/login", json={"username": "staff", "password": PASSWORD}
        ).status_code
        == 401
    )
    assert client.patch(f"/api/v1/users/{user['id']}", json={"active": True}).status_code == 200
    assert client.get("/api/v1/auth/me", headers=headers(pair)).status_code == 401
    active_pair = account_login(client)
    assert client.post(f"/api/v1/users/{user['id']}/revoke-sessions").status_code == 204
    assert client.get("/api/v1/auth/me", headers=headers(active_pair)).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": active_pair["refresh_token"]}
        ).status_code
        == 401
    )
    assert account_login(client)["user"]["role"] == "OPERATOR"


def test_password_reset_requires_change_and_revokes_all_old_credentials(client):
    admin_session(client)
    user = create_account(client)
    pair = account_login(client)
    temporary = "new-temporary-password-987"
    assert (
        client.post(
            f"/api/v1/users/{user['id']}/password", json={"password": temporary}
        ).status_code
        == 204
    )
    assert client.get("/api/v1/auth/me", headers=headers(pair)).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/auth/login", json={"username": "staff", "password": PASSWORD}
        ).status_code
        == 401
    )
    reset_pair = account_login(client, password=temporary)
    assert reset_pair["user"]["must_change_password"] is True
    assert client.get("/api/v1/auth/me", headers=headers(reset_pair)).status_code == 200
    assert client.get("/api/v1/decisions/", headers=headers(reset_pair)).status_code == 403
    wrong = client.post(
        "/api/v1/auth/password",
        headers=headers(reset_pair),
        json={"current_password": "wrong-password-123", "new_password": "chosen-password-456"},
    )
    assert wrong.status_code == 401
    updated = client.post(
        "/api/v1/auth/password",
        headers=headers(reset_pair),
        json={"current_password": temporary, "new_password": "chosen-password-456"},
    )
    assert updated.status_code == 200, updated.text
    assert updated.json()["user"]["must_change_password"] is False
    assert client.get("/api/v1/decisions/", headers=headers(updated.json())).status_code == 200
    assert client.get("/api/v1/auth/me", headers=headers(reset_pair)).status_code == 401
    assert client.get("/api/v1/audit/verify").json()["ok"] is True
    with client.app.state.session_factory() as session:
        payloads = json.dumps([event.payload for event in session.query(AuditEvent)])
        assert (
            temporary not in payloads
            and PASSWORD not in payloads
            and "chosen-password-456" not in payloads
        )


def test_new_account_forced_change_and_self_lockout_safeguards(client):
    admin, _ = admin_session(client)
    assert client.patch(f"/api/v1/users/{admin['id']}", json={"active": False}).status_code == 400
    assert (
        client.patch(f"/api/v1/users/{admin['id']}", json={"role": "OPERATOR"}).status_code == 400
    )
    assert (
        client.post(
            f"/api/v1/users/{admin['id']}/password", json={"password": PASSWORD}
        ).status_code
        == 400
    )
    user = create_account(client, force=True)
    pair = account_login(client)
    assert pair["user"]["must_change_password"] is True
    assert client.get("/api/v1/registry/profiles", headers=headers(pair)).status_code == 403
    with client.app.state.session_factory() as session:
        original = session.get(User, admin["id"])
        assert original.active and original.role == "ADMIN"
    assert client.get(f"/api/v1/users/{user['id']}").json()["must_change_password"] is True


def test_operator_ownership_and_diagnostic_redaction(client):
    admin_session(client)
    _, image = cv2.imencode(".png", np.zeros((20, 40, 3), dtype=np.uint8))

    def analyze():
        result = client.post(
            "/api/v1/decisions/analyze?profile_key=UNKNOWN",
            files={"file": ("note.png", image.tobytes(), "image/png")},
        )
        assert result.status_code == 201, result.text
        return result.json()

    original = analyze()
    assert original["evidence_refs"]
    user = create_account(client)
    client.headers.update(headers(account_login(client)))
    own = analyze()
    assert own["evidence_refs"] == [] and own["evidence"] == []
    assert set(own["reasons"][0]) == {"code"}
    assert client.get(f"/api/v1/decisions/{original['id']}").status_code == 404
    items = client.get("/api/v1/decisions/").json()["items"]
    assert len(items) == 1 and items[0]["operator_id"] == user["id"]
