"""Offline-first synchronisation of decisions to the central platform."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from .ports import UnitOfWork

UowFactory = Callable[[], UnitOfWork]


class SyncTransport(Protocol):
    def publish(self, payload: dict[str, Any], *, idempotency_key: str) -> None: ...


class HttpSyncTransport:
    """Minimal HTTP transport used by the edge node and by Docker sync workers."""

    def __init__(self, base_url: str, *, token: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def publish(self, payload: dict[str, Any], *, idempotency_key: str) -> None:  # pragma: no cover
        import httpx

        headers = {"Idempotency-Key": idempotency_key}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        response = httpx.post(
            f"{self.base_url}/api/v1/sync/events",
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        acknowledgement = response.json()
        if not isinstance(acknowledgement, dict) or acknowledgement.get("accepted") is not True:
            raise ValueError("central platform did not acknowledge durable acceptance")


class SyncService:
    def __init__(self, uow_factory: UowFactory, *, max_attempts: int = 12) -> None:
        self.uow_factory = uow_factory
        self.max_attempts = max_attempts

    def flush(self, transport: SyncTransport, *, batch_size: int = 50) -> dict[str, int]:
        published = 0
        failed = 0
        with self.uow_factory() as uow:
            messages = uow.outbox.claim(batch_size)
            for message in messages:
                try:
                    transport.publish(message.payload, idempotency_key=message.idempotency_key)
                except Exception as exc:  # noqa: BLE001 - retried with backoff
                    uow.outbox.mark_failed(message, str(exc), max_attempts=self.max_attempts)
                    failed += 1
                else:
                    uow.outbox.mark_published(message)
                    published += 1
            uow.commit()
        return {"published": published, "failed": failed}
