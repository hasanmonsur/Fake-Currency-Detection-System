import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from banknoteai.infrastructure.db.models import User


def test_session_control_migration_preserves_existing_sqlite_accounts(tmp_path):
    backend = Path(__file__).resolve().parents[1]
    database = tmp_path / "legacy.db"
    environment = os.environ.copy()
    environment["BNAI_DATABASE_URL"] = f"sqlite:///{database.as_posix()}"
    command = [sys.executable, "-m", "alembic", "upgrade"]
    subprocess.run(
        [*command, "ff1fa018761d"], cwd=backend, env=environment, check=True, capture_output=True
    )
    with sqlite3.connect(database) as connection:
        connection.execute("""INSERT INTO users
            (id, username, email, password_hash, role, active, created_at, updated_at)
            VALUES ('legacy', 'legacy-admin', 'legacy@example.test', 'hash-fixture', 'ADMIN', 1,
                    CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)""")
    subprocess.run(
        [*command, "head"], cwd=backend, env=environment, check=True, capture_output=True
    )
    engine = create_engine(environment["BNAI_DATABASE_URL"])
    try:
        with Session(engine) as session:
            user = session.get(User, "legacy")
            assert user.username == "legacy-admin" and user.active
            assert user.auth_version == 0
            assert user.must_change_password is False
    finally:
        engine.dispose()
