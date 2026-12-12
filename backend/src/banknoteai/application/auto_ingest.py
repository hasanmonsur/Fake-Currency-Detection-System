"""Automatic ingestion: watch a folder, analyze every new note image once.

The loop is deliberately boring and fail-closed:

* files are deduplicated by (SHA-256, profile) — restarts never re-decide
  the same image for the same profile;
* when routing OCR is enabled, each image is OCR-read first and routed to
  the best enabled profile for its detected currency/denomination
  (exact > same currency > configured fallback); an OCR failure never
  blocks analysis — the configured fallback profile is used;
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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..domain.errors import PolicyViolation
from ..infrastructure.security.crypto import sha256_hex
from ..vision.ocr import run_ocr
from .auth import DeviceService
from .authentication import AuthenticationService
from .learning import LearningService
from .ports import UnitOfWork
from .profile_routing import RoutingDecision, route_profile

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
    for kind in ("classifier", "anomaly", "authenticity"):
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
        authenticity=runtimes.get("authenticity"),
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
        profile_provider: Any = None,
        ocr_reader: Callable[[Any], dict[str, Any] | None] | None = None,
        route_by_ocr: bool = False,
    ) -> None:
        self.uow_factory = uow_factory
        self.authentication = authentication
        self.watch_dir = Path(watch_dir)
        self.profile_key = profile_key
        self.device_serial = device_serial
        self.username = username
        self.interval_seconds = interval_seconds
        # Automatic per-image profile routing: OCR-read the note, then pick
        # the best enabled profile (exact > same currency > fallback).
        self.profile_provider = (
            profile_provider
            if profile_provider is not None
            else getattr(authentication, "profiles", None)
        )
        self.ocr_reader = ocr_reader or run_ocr
        self.route_by_ocr = route_by_ocr
        # OCR routing is deterministic per image; cache decisions by SHA so
        # rescans don't re-OCR every already-decided file just to skip it.
        # Invalidated whenever the enabled-profile signature changes.
        self._route_cache: dict[str, RoutingDecision] = {}
        self._route_cache_signature: tuple = ()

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
    def _route_image(self, data: bytes, profiles: list[Any], digest: str) -> RoutingDecision:
        """OCR-read the image and pick its best profile; never raises."""
        if not self.route_by_ocr:
            return RoutingDecision(self.profile_key, None, None, "fallback", 0.0, ())
        cached = self._route_cache.get(digest)
        if cached is not None:
            return cached
        ocr_result: dict[str, Any] | None = None
        try:
            image = _decode_image_bytes(data)
            if image is not None:
                ocr_result = self.ocr_reader(image)
        except Exception:  # noqa: BLE001 - routing must never block analysis
            logger.warning(
                "auto-ingest routing OCR failed; using fallback profile %s",
                self.profile_key,
                exc_info=True,
            )
        decision = route_profile(ocr_result, profiles, self.profile_key)
        self._route_cache[digest] = decision
        return decision

    def _enabled_profiles(self) -> list[Any]:
        if not self.route_by_ocr or self.profile_provider is None:
            return []
        try:
            reload = getattr(self.profile_provider, "reload", None)
            if callable(reload):
                reload()  # pick up profiles enabled/approved since last scan
            return list(self.profile_provider.list())
        except Exception:  # noqa: BLE001 - fall back to the configured profile
            logger.exception("auto-ingest: profile provider unavailable; using fallback")
            return []

    # ------------------------------------------------------------------
    def scan_once(self) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "scanned": 0,
            "processed": 0,
            "skipped": 0,
            "errors": 0,
            "profile_key": self.profile_key,
            "profiles": {},
            "routing": {},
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
        profiles = self._enabled_profiles()
        signature = tuple(
            sorted(
                (
                    str(p.key),
                    str(getattr(p, "profile_version", "")),
                    bool(getattr(p, "enabled", True)),
                )
                for p in profiles
            )
        )
        if signature != self._route_cache_signature:
            self._route_cache.clear()
            self._route_cache_signature = signature
        for path in files:
            try:
                data = path.read_bytes()
                digest = sha256_hex(data)
                route = self._route_image(data, profiles, digest)
                profile_key = route.profile_key
                with self.uow_factory() as uow:
                    existing = uow.decisions.by_image_sha(digest, profile_key)
                    uow.commit()
                if existing is not None:
                    summary["skipped"] += 1
                    continue
                self.authentication.analyze_upload(
                    profile_key=profile_key,
                    image_bytes=data,
                    content_type=CONTENT_TYPES[path.suffix.lower()],
                    actor=operator,
                    device_id=device.id,
                    routing_info=route.to_dict(),
                )
                summary["processed"] += 1
                summary["profiles"][profile_key] = summary["profiles"].get(profile_key, 0) + 1
                summary["routing"][route.basis] = summary["routing"].get(route.basis, 0) + 1
                logger.info(
                    "auto-ingest analyzed %s via %s (basis=%s detected=%s/%s)",
                    path.name,
                    profile_key,
                    route.basis,
                    route.detected_currency,
                    route.detected_denomination,
                )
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


def reset_analysis_data(
    uow_factory: UowFactory, actor: Any, evidence_store: Any = None
) -> dict[str, Any]:
    """Clear ALL analysis data and purge its retained note images.

    Deletes every decision, teaching sample and decision-outbox message,
    plus the evidence-object registrations and encrypted image blobs that
    belong solely to them. Blobs still referenced by capture frames are
    kept. Audit events are deliberately retained (the hash chain is the
    point); an `analysis.reset` event records the counts.
    """
    with uow_factory() as uow:
        decision_rows = uow.decisions.list(limit=1_000_000)
        learning_rows = uow.learning.list(limit=1_000_000)
        evidence_rows = uow.evidence_objects.list_all()
        purge_shas = {row.image_sha256 for row in decision_rows if row.image_sha256}
        purge_shas.update(row.sha256 for row in learning_rows)
        # Orphaned blobs from earlier resets are analysis images too: purge
        # every evidence blob not still referenced by a capture frame.
        purge_shas.update(row.sha256 for row in evidence_rows)
        purge_shas.difference_update(uow.frames.shas())
        purge_keys = [row.storage_key for row in evidence_rows if row.sha256 in purge_shas]
        known_shas = {row.sha256 for row in evidence_rows}
        purge_keys += [f"{sha[:2]}/{sha}.bin" for sha in sorted(purge_shas - known_shas)]

        decisions_deleted = uow.decisions.delete_all()
        learning_deleted = uow.learning.delete_all()
        evidence_deleted = uow.evidence_objects.delete_by_shas(purge_shas)
        outbox_deleted = uow.outbox.delete_by_aggregate("decision")
        uow.audit.append(
            actor=actor.username,
            actor_role=actor.role,
            action="analysis.reset",
            resource_type="analysis_data",
            resource_id=None,
            payload={
                "decisions_deleted": decisions_deleted,
                "learning_samples_deleted": learning_deleted,
                "outbox_messages_deleted": outbox_deleted,
                "evidence_objects_deleted": evidence_deleted,
                "note_images_purged": len(purge_keys),
            },
        )
        uow.commit()

    images_deleted = 0
    if evidence_store is not None:
        for storage_key in purge_keys:
            try:
                if evidence_store.delete(storage_key):
                    images_deleted += 1
            except Exception:  # noqa: BLE001 - DB rows are gone; log and continue purging
                logger.exception("reset: failed to purge evidence blob %s", storage_key)
    return {
        "decisions_deleted": decisions_deleted,
        "learning_samples_deleted": learning_deleted,
        "outbox_messages_deleted": outbox_deleted,
        "evidence_objects_deleted": evidence_deleted,
        "note_images_deleted": images_deleted,
        "reset_at": datetime.now(UTC).isoformat(),
    }


class OcrBackfillService:
    """Cron job: OCR every analyzed decision image once, queue it for teaching.

    For each recent decision whose image has no learning sample yet, run the
    full OCR pipeline and create an UNKNOWN-labelled sample (serial/digit
    core pre-filled from OCR candidates). Humans confirm/correct labels in
    the Learn page — the cron job never asserts authenticity.
    """

    def __init__(
        self,
        uow_factory: UowFactory,
        authentication: AuthenticationService,
        learning: LearningService,
        *,
        username: str = "admin",
        batch_size: int = 5,
    ) -> None:
        self.uow_factory = uow_factory
        self.authentication = authentication
        self.learning = learning
        self.username = username
        self.batch_size = batch_size

    def _operator(self):
        with self.uow_factory() as uow:
            user = uow.users.by_username(self.username.strip().casefold())
            uow.commit()
            return user

    def run_once(self) -> dict[str, Any]:
        from .authentication import _sniff_content_type

        summary: dict[str, Any] = {"checked": 0, "created": 0, "skipped": 0, "errors": 0}
        operator = self._operator()
        if operator is None:
            summary["error"] = f"service operator {self.username!r} not found"
            return summary

        with self.uow_factory() as uow:
            candidates = [
                row
                for row in uow.decisions.list(limit=200)
                if row.image_sha256 and uow.learning.by_sha(row.image_sha256) is None
            ][: self.batch_size]
            candidate_ids = [row.id for row in candidates]
            uow.commit()

        for decision_id in candidate_ids:
            summary["checked"] += 1
            try:
                data, content_type = self.authentication.get_decision_image(decision_id, operator)
                image = _decode_image_bytes(data)
                ocr_result = (
                    run_ocr(image) if (self.learning.enable_ocr and image is not None) else None
                )
                serial = ""
                if ocr_result and ocr_result.get("serial_candidates"):
                    serial = ocr_result["serial_candidates"][0]
                self.learning.create_sample(
                    actor=operator,
                    image_bytes=data,
                    content_type=content_type
                    if content_type.startswith("image/")
                    else _sniff_content_type(data),
                    profile_key=next(
                        (r.profile_key for r in [self._decision(decision_id)] if r is not None),
                        "UNKNOWN",
                    ),
                    authenticity="unknown",
                    side="front",
                    physical_note_id="",
                    serial=serial,
                    note=f"auto-read cron enrichment from decision {decision_id}",
                    ocr_result=ocr_result,
                )
                summary["created"] += 1
            except PolicyViolation:
                summary["skipped"] += 1
            except Exception:  # noqa: BLE001 - one bad image must not stop the batch
                summary["errors"] += 1
                logger.exception("ocr-backfill failed for decision %s", decision_id)
        return summary

    def _decision(self, decision_id: str):
        with self.uow_factory() as uow:
            row = uow.decisions.get(decision_id)
            uow.commit()
            return row


def _decode_image_bytes(data: bytes):
    import cv2
    import numpy as np

    buffer = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
