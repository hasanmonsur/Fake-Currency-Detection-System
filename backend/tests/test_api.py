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
