"""Tiny in-process cron scheduler for background jobs.

Jobs are plain callables returning a small summary dict. The scheduler runs
due jobs sequentially in a worker thread (actions are CPU/IO heavy: image
analysis, OCR, network sync), records last run/result/error, and never lets
one job's failure stop the loop or other jobs. Status is queryable and jobs
can be triggered immediately via the system API.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class CronJob:
    name: str
    interval_seconds: int
    action: Callable[[], dict[str, Any]]
    enabled: bool = True
    last_run_at: datetime | None = None
    next_run_at: datetime | None = None
    last_result: dict[str, Any] | None = None
    last_error: str | None = None
    runs: int = 0

    def due(self, now: datetime) -> bool:
        return self.enabled and (self.next_run_at is None or self.next_run_at <= now)

    def record(self, result: dict[str, Any] | None, error: str | None, now: datetime) -> None:
        self.last_run_at = now
        self.next_run_at = now + timedelta(seconds=max(self.interval_seconds, 1))
        self.last_result = result
        self.last_error = error
        self.runs += 1

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "interval_seconds": self.interval_seconds,
            "enabled": self.enabled,
            "runs": self.runs,
            "last_run_at": self.last_run_at.isoformat() if self.last_run_at else None,
            "next_run_at": self.next_run_at.isoformat() if self.next_run_at else None,
            "last_result": self.last_result,
            "last_error": self.last_error,
        }


class CronScheduler:
    def __init__(self, jobs: list[CronJob] | None = None) -> None:
        self.jobs: dict[str, CronJob] = {job.name: job for job in (jobs or [])}
        # Serialize per job, not globally: a manual run-now must never overlap
        # a scheduled run of the SAME job (dedupe races in the ingest scan
        # produced duplicate decisions before this lock existed), but a long
        # folder-ingest scan must not starve ocr-backfill/sync-flush — with a
        # single global lock the backfill literally never ran while scans
        # were in flight, so no teaching samples were ever created.
        self._locks: dict[str, threading.Lock] = {name: threading.Lock() for name in self.jobs}

    def register(self, job: CronJob) -> None:
        self.jobs[job.name] = job
        self._locks.setdefault(job.name, threading.Lock())

    def status(self) -> list[dict[str, Any]]:
        return [self.jobs[name].status() for name in sorted(self.jobs)]

    def _execute(self, job: CronJob, now: datetime) -> None:
        with self._locks.setdefault(job.name, threading.Lock()):
            try:
                result = job.action()
                job.record(result if isinstance(result, dict) else {"result": result}, None, now)
                logger.info("cron job %s -> %s", job.name, job.last_result)
            except Exception as exc:  # noqa: BLE001 - a failed job must surface, not kill the loop
                job.record(None, f"{type(exc).__name__}: {exc}", now)
                logger.exception("cron job %s failed", job.name)

    def run_due(self, now: datetime | None = None) -> list[str]:
        """Execute every due job once (synchronous; call from a worker thread)."""
        current = now or _utcnow()
        ran = []
        for job in self.jobs.values():
            if job.due(current):
                self._execute(job, current)
                ran.append(job.name)
        return ran

    def run_now(self, name: str) -> dict[str, Any]:
        job = self.jobs.get(name)
        if job is None:
            raise KeyError(f"unknown cron job: {name}")
        self._execute(job, _utcnow())
        return job.status()

    async def run_loop(self, stop_event: asyncio.Event) -> None:
        logger.info("cron scheduler started with jobs: %s", sorted(self.jobs))
        while not stop_event.is_set():
            await asyncio.to_thread(self.run_due)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=1.0)
            except TimeoutError:
                pass


def apply_persisted_states(scheduler: CronScheduler, uow_factory: Callable[[], Any]) -> None:
    """Restore persisted on/off, interval and deleted states at startup."""
    try:
        with uow_factory() as uow:
            rows = list(uow.job_settings.all())
            uow.commit()
    except Exception:  # noqa: BLE001 - scheduling must still start if the DB is unavailable here
        logger.exception("could not load persisted job states; using defaults")
        return
    for row in rows:
        if row.deleted:
            scheduler.jobs.pop(row.name, None)
            scheduler._locks.pop(row.name, None)  # noqa: SLF001 - same-package scheduler internals
            continue
        job = scheduler.jobs.get(row.name)
        if job is None:
            continue
        job.enabled = row.enabled
        if row.interval_seconds:
            job.interval_seconds = row.interval_seconds


def persist_job_state(
    uow_factory: Callable[[], Any], *, name: str, enabled: bool, actor: Any
) -> None:
    """Persist one job's on/off state and audit the toggle."""
    with uow_factory() as uow:
        uow.job_settings.set_enabled(name, enabled)
        uow.audit.append(
            actor=actor.username,
            actor_role=actor.role,
            action="system.job_toggled",
            resource_type="cron_job",
            resource_id=name,
            payload={"enabled": enabled},
        )
        uow.commit()
