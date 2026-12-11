"""Provision an existing PostgreSQL server and the first portal administrator.

Supply the database password in BNAI_POSTGRES_PASSWORD, never in command arguments.
Existing databases/accounts are preserved; no password is reset by this command.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

import psycopg
from dotenv import set_key
from psycopg import sql
from sqlalchemy.engine import URL

from banknoteai.application.auth import AuthService
from banknoteai.config import Settings
from banknoteai.domain.enums import ActorRole
from banknoteai.infrastructure.db.session import create_engine_from_settings, create_session_factory
from banknoteai.infrastructure.db.uow import SqlUnitOfWork
from banknoteai.infrastructure.registry_provider import seed_profiles
from banknoteai.infrastructure.security.jwt import JwtIssuer
from banknoteai.infrastructure.security.passwords import verify_password

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
ENV = ROOT / "backend" / ".env"
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def restrict(path: Path, directory=False):
    if os.name == "nt":
        grant = f"{getpass.getuser()}:{'(OI)(CI)' if directory else ''}F"
        subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", grant],
            check=True,
            capture_output=True,
            creationflags=HIDDEN,
        )
    else:
        path.chmod(0o700 if directory else 0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5432)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--database", default="banknoteai")
    args = parser.parse_args()
    password = os.environ.get("BNAI_POSTGRES_PASSWORD")
    if not password:
        raise SystemExit("Set BNAI_POSTGRES_PASSWORD before provisioning")
    LOCAL.mkdir(exist_ok=True)
    restrict(LOCAL, directory=True)
    with psycopg.connect(
        host=args.host,
        port=args.port,
        user=args.user,
        password=password,
        dbname="postgres",
        autocommit=True,
    ) as connection:
        if not connection.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (args.database,)
        ).fetchone():
            connection.execute(
                sql.SQL("CREATE DATABASE {} OWNER {}").format(
                    sql.Identifier(args.database), sql.Identifier(args.user)
                )
            )

    login_path = LOCAL / "login.json"
    if login_path.exists():
        login = json.loads(login_path.read_text(encoding="utf-8"))
    else:
        login = {"username": "admin", "password": secrets.token_urlsafe(18)}
        login_path.write_text(json.dumps(login, indent=2), encoding="utf-8")
    previous = Settings(_env_file=ENV if ENV.exists() else None)
    url = URL.create(
        "postgresql+psycopg",
        username=args.user,
        password=password,
        host=args.host,
        port=args.port,
        database=args.database,
    )
    values = {
        "BNAI_DATABASE_URL": url.render_as_string(hide_password=False),
        "BNAI_API_HOST": "127.0.0.1",
        "BNAI_ENV": "dev",
    }
    if not ENV.exists():
        values.update(
            {
                "BNAI_JWT_SECRET": secrets.token_urlsafe(48),
                "BNAI_BOOTSTRAP_TOKEN": secrets.token_urlsafe(32),
                "BNAI_EVIDENCE_ENCRYPTION_KEY": previous.evidence_encryption_key,
            }
        )
    for name, value in values.items():
        set_key(ENV, name, value)
    restrict(ENV)
    environment = os.environ.copy()
    environment["BNAI_DATABASE_URL"] = url.render_as_string(hide_password=False)
    environment.pop("BNAI_POSTGRES_PASSWORD", None)
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT / "backend",
        env=environment,
        check=True,
        creationflags=HIDDEN,
    )
    settings = Settings(_env_file=ENV)
    engine = create_engine_from_settings(settings)
    try:
        factory = create_session_factory(engine)
        seed_profiles(factory, settings.registry_dir)
        with SqlUnitOfWork(factory) as uow:
            existing = uow.users.by_username(login["username"])
            if existing and not verify_password(login["password"], existing.password_hash):
                raise SystemExit("Administrator already exists; its password was not changed")
        if not existing:
            AuthService(lambda: SqlUnitOfWork(factory), JwtIssuer(settings)).bootstrap_user(
                username=login["username"],
                email="admin@banknoteai.local",
                password=login["password"],
                role=ActorRole.ADMIN,
            )
    finally:
        engine.dispose()
    print(f"PostgreSQL ready: {args.host}:{args.port}/{args.database}")
    print(f"Portal username: {login['username']}")
    print(f"Portal password: {login['password']}")
    print("Local configuration: backend/.env; portal credentials: .local/login.json (Git ignored).")


if __name__ == "__main__":
    main()
