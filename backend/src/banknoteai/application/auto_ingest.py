"""Automatic ingestion: watch a folder, analyze every new note image once.

The loop is deliberately boring and fail-closed:

* files are deduplicated by (SHA-256, profile) — restarts never re-decide
  the same image for the same profile;
* every file goes through the full production analyze path (encrypted
  evidence, vision pipeline with active signed models, decision engine,
  audit chain + outbox) attributed to a dedicated auto-ingest device and
  the configured service operator;
* a corrupt/undecodable file is counted as an error and skipped — it never
  stops the loop or blocks later files;
* decisions are ordinary DecisionRecords, so the Decisions page, replay,
  CSV export and sync all include auto-analyzed notes without special cases.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..infrastructure.security.crypto import sha256_hex
from .auth import DeviceService
from .authentication import AuthenticationService
from .ports import UnitOfWork

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}
ALL_CHANNELS = ["RGB_FRONT", "RGB_BACK", "UV", "INFRARED", "TRANSMITTED", "MAGNETIC", "THICKNESS"]

UowFactory = Callable[[], UnitOfWork]


def build_auto_pipeline(factory, settings):
    """Mirror api/deps vision wiring: active signed models only, fail-closed."""
    from ..application.models import ModelService
    from ..infrastructure.db.uow import SqlUnitOfWork
    from ..infrastructure.security.crypto import sha256_hex as _sha
    from ..infrastructure.storage.evidence import ModelBundleStore
    from ..vision.anomaly import PaDiMRuntime, PatchCoreRuntime
    from ..vision.onnx import OnnxRuntime
    from ..vision.pipeline import VisionPipeline
    from ..vision.templates import FileSystemTemplateRepository

    store = ModelBundleStore(settings.models_dir)
    service = ModelService(
        lambda: SqlUnitOfWork(factory),
        bundle_store=store,
        pinned_public_keys=settings.pinned_model_public_keys,
        require_commercial_release=settings.env in ("prod", "production", "staging"),
    )
    runtimes = {}
    for kind in ("classifier", "anomaly"):
        active = service.active(kind)
        if active is None:
            continue
        try:
            service.verify_for_activation(active)
            if _sha(store.get(active.storage_key)) != active.sha256:
                raise ValueError("active model artifact digest mismatch")
            model_type = active.manifest.get("runtime", {}).get("model_type")
            if model_type == "patchcore":
                runtimes[kind] = PatchCoreRuntime(store.path(active.storage_key), active.manifest)
            elif model_type == "padim":
                runtimes[kind] = PaDiMRuntime(store.path(active.storage_key), active.manifest)
            else:
                runtimes[kind] = OnnxRuntime(store.path(active.storage_key), active.manifest)
        except Exception:  # noqa: BLE001 - fail-closed: pipeline reports UNAVAILABLE
            logger.exception("auto-ingest: active %s model could not be loaded", kind)
    return VisionPipeline(
        templates=FileSystemTemplateRepository(settings.templates_dir),
        enable_ocr=settings.enable_ocr,
        classifier=runtimes.get("classifier"),
        anomaly=runtimes.get("anomaly"),
    )


class AutoIngestService:
    def __init__(
        self,
        uow_factory: UowFactory,
        authentication: AuthenticationService,
        *,
        watch_dir: Path,
        profile_key: str,
        device_serial: str = "AUTO-INGEST-01",
        username: str = "admin",
        interval_seconds: int = 60,
    ) -> None:
        self.uow_factory = uow_factory
        self.authentication = authentication
        self.watch_dir = Path(watch_dir)
        self.profile_key = profile_key
        self.device_serial = device_serial
        self.username = username
        self.interval_seconds = interval_seconds

    # ------------------------------------------------------------------
    def _operator_and_device(self):
        with self.uow_factory() as uow:
            operator = uow.users.by_username(self.username.strip().casefold())
            if operator is None:
                return None, None
            device = uow.devices.by_serial(self.device_serial)
            uow.commit()
        if device is None:
            devices = DeviceService(self.uow_factory, settings=None)  # type: ignore[arg-type]
            device, _key = devices.enrol(
                actor=operator,
                name="Automatic ingest watcher",
                serial_number=self.device_serial,
                model="folder-watcher",
                location=str(self.watch_dir),
                channels=ALL_CHANNELS,
            )
            logger.info("auto-ingest device enrolled: %s (%s)", device.serial_number, device.id)
        return operator, device

    # ------------------------------------------------------------------
    def scan_once(self) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "scanned": 0,
            "processed": 0,
            "skipped": 0,
            "errors": 0,
            "profile_key": self.profile_key,
        }
        if not self.watch_dir.is_dir():
            summary["error"] = f"watch directory not found: {self.watch_dir}"
            return summary

        operator, device = self._operator_and_device()
        if operator is None or device is None:
            summary["error"] = f"service operator {self.username!r} not found"
            return summary

        files = sorted(
            p
            for p in self.watch_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        summary["scanned"] = len(files)
        for path in files:
            try:
                data = path.read_bytes()
                digest = sha256_hex(data)
                with self.uow_factory() as uow:
                    existing = uow.decisions.by_image_sha(digest, self.profile_key)
                    uow.commit()
                if existing is not None:
                    summary["skipped"] += 1
                    continue
                self.authentication.analyze_upload(
                    profile_key=self.profile_key,
                    image_bytes=data,
                    content_type=CONTENT_TYPES[path.suffix.lower()],
                    actor=operator,
                    device_id=device.id,
                )
                summary["processed"] += 1
                logger.info("auto-ingest analyzed %s", path.name)
            except Exception:  # noqa: BLE001 - one bad file must not stop the loop
                summary["errors"] += 1
                logger.exception("auto-ingest failed on %s", path)
        return summary

    # ------------------------------------------------------------------
    async def run_loop(self, stop_event: asyncio.Event) -> None:
        logger.info(
            "auto-ingest watching %s every %ss (profile %s)",
            self.watch_dir,
            self.interval_seconds,
            self.profile_key,
        )
        while not stop_event.is_set():
            try:
                summary = await asyncio.to_thread(self.scan_once)
                if summary.get("processed") or summary.get("errors"):
                    logger.info("auto-ingest scan: %s", summary)
            except Exception:  # noqa: BLE001
                logger.exception("auto-ingest scan failed")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                pass
