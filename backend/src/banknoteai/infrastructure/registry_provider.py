"""Database-backed currency profile provider with a bundled fallback."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from ..domain.audit import canonical_payload
from ..infrastructure.security.crypto import sha256_hex
from ..registry.loader import CurrencyRegistry, profile_from_dict
from .db.models import CurrencyProfileRecord
from .db.repositories import CurrencyProfileRepository


def profile_checksum(payload: dict[str, Any]) -> str:
    return sha256_hex(canonical_payload(payload))


def seed_profiles(session_factory: sessionmaker[Session], bundled_dir: Path) -> int:
    """Provision bundled profiles that are not yet in the database.

    Idempotent per profile key: existing records (including ones an
    administrator disabled or replaced via an approved proposal) are never
    overwritten; only bundled profiles missing from the registry table are
    inserted. Returns the number of profiles seeded by this call.
    """
    bundled = CurrencyRegistry.from_directory(bundled_dir)
    with session_factory() as session:
        existing = {record.key for record in CurrencyProfileRepository(session).all()}
        seeded = 0
        for profile in bundled.list(enabled_only=False):
            if profile.key in existing:
                continue
            payload = profile.to_dict()
            payload.pop("key", None)
            session.add(
                CurrencyProfileRecord(
                    key=profile.key,
                    version=profile.profile_version,
                    payload=jsonable(payload),
                    checksum=profile_checksum(payload),
                    enabled=profile.enabled,
                )
            )
            seeded += 1
        session.commit()
        return seeded


def jsonable(payload: Any) -> Any:
    import json

    return json.loads(json.dumps(payload, default=str))


class DbProfileProvider:
    """Resolves profiles from the registry table; reloads after an approval."""

    def __init__(self, session_factory: sessionmaker[Session], bundled_dir: Path) -> None:
        self.session_factory = session_factory
        self.bundled_dir = Path(bundled_dir)
        self._bundled = CurrencyRegistry.from_directory(self.bundled_dir)
        self._registry: CurrencyRegistry | None = None
        self.loaded_at: datetime | None = None

    # ------------------------------------------------------------------
    def _load(self) -> CurrencyRegistry:
        with self.session_factory() as session:
            records: Sequence[CurrencyProfileRecord] = CurrencyProfileRepository(session).all()
        profiles = {}
        for record in records:
            if not record.enabled:
                continue
            try:
                profiles[record.key] = profile_from_dict(_with_key(record.payload, record.key))
            except Exception:  # noqa: BLE001 - a bad row must not take the API down
                continue
        self._registry = CurrencyRegistry(profiles)
        self.loaded_at = datetime.now(UTC)
        return self._registry

    @property
    def registry(self) -> CurrencyRegistry:
        return self._registry or self._load()

    def reload(self) -> None:
        self._registry = None
        self._load()

    def resolve(self, code: str, denomination: int | None, series: str | None = None):
        return self.registry.resolve(code, denomination, series)

    def get(self, key: str):
        return self.registry.profiles.get(key)

    def list(self):
        return self.registry.list()

    @property
    def bundled(self) -> CurrencyRegistry:
        return self._bundled


def _with_key(payload: dict[str, Any], key: str) -> dict[str, Any]:
    data = dict(payload)
    data.setdefault("schema_version", 1)
    data.pop("key", None)
    return data
