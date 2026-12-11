"""Opt-in PostgreSQL integration, isolated from application data in a temporary schema."""

import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from test_api import bootstrap, login

from banknoteai.api.main import create_app
from banknoteai.config import Settings


@pytest.fixture
def postgres_client(tmp_path):
    dsn = os.environ.get("BNAI_TEST_POSTGRES_URL")
    if not dsn:
        pytest.skip("Set BNAI_TEST_POSTGRES_URL for isolated PostgreSQL integration")
    engine = create_engine(dsn)
    schema = "bnai_test_" + uuid4().hex
    assert schema.startswith("bnai_test_") and len(schema) == 42
    with engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    url = make_url(dsn).update_query_dict({"options": f"-csearch_path={schema}"})
    settings = Settings(
        _env_file=None,
        env="test",
        database_url=url.render_as_string(hide_password=False),
        evidence_dir=tmp_path / "evidence",
        models_dir=tmp_path / "models",
        enable_ocr=False,
    )
    try:
        with TestClient(create_app(settings)) as client:
            yield client
    finally:
        # schema is generated above, never read from external input.
        with engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        engine.dispose()


def test_postgresql_login_audit_and_sync_round_trip(postgres_client):
    client = postgres_client
    bootstrap(client)
    pair = login(client)
    client.headers["Authorization"] = "Bearer " + pair["access_token"]
    assert client.get("/api/v1/auth/me").json()["role"] == "ADMIN"
    assert len(client.get("/api/v1/registry/profiles").json()) == 2
    assert client.get("/api/v1/decisions/dashboard").status_code == 200
    received = client.post(
        "/api/v1/sync/events",
        headers={"Idempotency-Key": "pg:test:1"},
        json={"type": "integration.test"},
    )
    assert received.status_code == 200, received.text
    assert received.json()["duplicate"] is False
    duplicate = client.post(
        "/api/v1/sync/events",
        headers={"Idempotency-Key": "pg:test:1"},
        json={"type": "integration.test"},
    )
    assert duplicate.json()["duplicate"] is True
    rotated = client.post("/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]})
    assert rotated.status_code == 200, rotated.text
    assert client.get("/api/v1/audit/verify").json()["ok"] is True
