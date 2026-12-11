"""Engine / session factory helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, event, inspect
from sqlalchemy.orm import Session, sessionmaker

from ...config import Settings
from .base import Base


def create_engine_from_settings(settings: Settings) -> Engine:
    kwargs: dict = {"pool_pre_ping": True, "future": True}
    if settings.is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_size"] = 10
        kwargs["max_overflow"] = 20
    engine = create_engine(settings.database_url, **kwargs)
    if settings.is_sqlite:

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _record):  # pragma: no cover - sqlite only
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False, future=True)


def init_schema(engine: Engine) -> None:
    """Create tables directly. Intended for tests and local development only.

    Production deployments run Alembic migrations (``alembic upgrade head``).
    """

    Base.metadata.create_all(engine)


class SchemaDriftError(RuntimeError):
    """The live schema is missing columns the models require.

    Raised at startup instead of failing obscurely on the first query (the
    failure mode that broke login against a long-lived development database
    whose tables predated the user-session-controls migration).
    """


def schema_drift(engine: Engine) -> dict[str, list[str]]:
    """Map of table -> columns present in the models but missing in the database."""
    inspector = inspect(engine)
    drift: dict[str, list[str]] = {}
    existing_tables = set(inspector.get_table_names())
    for table_name, table in Base.metadata.tables.items():
        if table_name not in existing_tables:
            drift[table_name] = sorted(col.name for col in table.columns)
            continue
        live_columns = {col["name"] for col in inspector.get_columns(table_name)}
        missing = sorted(col.name for col in table.columns if col.name not in live_columns)
        if missing:
            drift[table_name] = missing
    return drift


def assert_schema_current(engine: Engine) -> None:
    drift = schema_drift(engine)
    if drift:
        detail = "; ".join(
            f"{table}: missing {', '.join(columns)}" for table, columns in sorted(drift.items())
        )
        raise SchemaDriftError(
            f"database schema drift detected ({detail}); "
            "run `alembic upgrade head` or recreate the development database"
        )


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
