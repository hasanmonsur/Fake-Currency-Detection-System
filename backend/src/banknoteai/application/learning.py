"""Manual learning: operator-taught samples, OCR assist and dataset export.

The loop is deliberately human-in-the-loop:

1. Operator scans/uploads a note image.
2. OCR reads all text (shown in the portal with lines/confidences and
   serial candidates) — suggestions only, never labels.
3. A human sets authenticity/side/serial/note and saves the sample. The
   image is stored encrypted; OCR text is kept as context.
4. Export turns a profile's samples into a versioned dataset manifest
   (grouped splits by physical note) that the ML trainers consume after the
   standard audit. Export reports audit results honestly; ineligible
   datasets (missing splits/labels) stay ineligible until more samples arrive.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..domain.errors import PolicyViolation
from ..infrastructure.db.models import LearningSample
from ..ml.dataset import DatasetManifest, audit_dataset, grouped_split
from ..vision.ocr import run_ocr
from .ports import EvidenceStorePort, UnitOfWork
from .profile_routing import detect_currency_hints

UowFactory = Callable[[], UnitOfWork]

logger = logging.getLogger(__name__)

AUTHENTICITIES = {"genuine", "counterfeit", "unknown"}
SIDES = {"front", "back"}
_CONTENT_TYPE_SUFFIX = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/tiff": ".tiff",
}


def _utcnow() -> datetime:
    return datetime.now(UTC)


class LearningService:
    def __init__(
        self,
        uow_factory: UowFactory,
        evidence_store: EvidenceStorePort,
        *,
        enable_ocr: bool = True,
        max_upload_bytes: int = 25 * 1024 * 1024,
        allowed_image_types: Sequence[str] = (
            "image/jpeg",
            "image/png",
            "image/webp",
            "image/tiff",
        ),
        export_root: Path | None = None,
    ) -> None:
        self.uow_factory = uow_factory
        self.evidence_store = evidence_store
        self.enable_ocr = enable_ocr
        self.max_upload_bytes = max_upload_bytes
        self.allowed_image_types = set(allowed_image_types)
        self.export_root = Path(export_root) if export_root else None

    # ------------------------------------------------------------------
    def read_ocr(self, image_bytes: bytes) -> dict[str, Any]:
        """OCR any scanned/uploaded image. Unavailable engine degrades gracefully."""
        image = _decode(image_bytes)
        if self.enable_ocr:
            result = run_ocr(image)
            if result is not None:
                hints = detect_currency_hints(result)
                return {
                    **result,
                    "detected_currency": hints.currency,
                    "detected_denomination": hints.denomination,
                }
        return {
            "text": "",
            "lines": [],
            "engine": "unavailable",
            "serial_candidates": [],
            "detected_currency": None,
            "detected_denomination": None,
        }

    # ------------------------------------------------------------------
    def create_sample(
        self,
        *,
        actor: Any,
        image_bytes: bytes,
        content_type: str,
        profile_key: str,
        authenticity: str,
        side: str = "front",
        physical_note_id: str = "",
        serial: str = "",
        note: str = "",
        ocr_result: dict[str, Any] | None = None,
    ) -> LearningSample:
        if not image_bytes or len(image_bytes) > self.max_upload_bytes:
            raise PolicyViolation("image size outside permitted range")
        if content_type not in self.allowed_image_types:
            raise PolicyViolation(f"unsupported image type {content_type!r}")
        profile_key = profile_key.strip()
        if not profile_key or len(profile_key) > 64:
            raise PolicyViolation("profile_key is required (max 64 characters)")
        if authenticity not in AUTHENTICITIES:
            raise PolicyViolation(f"authenticity must be one of {sorted(AUTHENTICITIES)}")
        if side not in SIDES:
            raise PolicyViolation("side must be 'front' or 'back'")

        image = _decode(image_bytes)
        ocr = (
            ocr_result if ocr_result is not None else (run_ocr(image) if self.enable_ocr else None)
        )
        serial_value = serial.strip() or None
        if serial_value is None and ocr is not None and ocr["serial_candidates"]:
            serial_value = ocr["serial_candidates"][0]

        stored = self.evidence_store.put(image_bytes, content_type=content_type)
        note_id = physical_note_id.strip() or f"manual-{stored.sha256[:12]}"

        with self.uow_factory() as uow:
            existing = uow.learning.by_sha(stored.sha256)
            if existing is not None and existing.profile_key == profile_key:
                raise PolicyViolation(
                    "this exact image is already a learning sample for this profile "
                    f"({existing.id}, label={existing.authenticity})"
                )
            sample = uow.learning.add(
                LearningSample(
                    profile_key=profile_key,
                    authenticity=authenticity,
                    side=side,
                    channel="RGB_FRONT",
                    physical_note_id=note_id[:128],
                    serial=serial_value[:64] if serial_value else None,
                    ocr_text=(ocr["text"] if ocr else None),
                    ocr_engine=(
                        ocr["engine"]
                        if ocr
                        else ("disabled" if not self.enable_ocr else "unavailable")
                    ),
                    note=note.strip()[:2000] or None,
                    storage_key=stored.storage_key,
                    sha256=stored.sha256,
                    content_type=content_type,
                    created_by=actor.id,
                )
            )
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="learning.sample_created",
                resource_type="learning_sample",
                resource_id=sample.id,
                payload={
                    "profile_key": profile_key,
                    "authenticity": authenticity,
                    "physical_note_id": note_id[:128],
                    "image_sha256": stored.sha256,
                },
            )
            uow.commit()
            return sample

    # ------------------------------------------------------------------
    def list_samples(
        self, *, profile_key: str | None = None, limit: int = 100
    ) -> Sequence[LearningSample]:
        with self.uow_factory() as uow:
            return uow.learning.list(profile_key=profile_key, limit=limit)

    def get_sample_with_image(self, sample_id: str) -> tuple[LearningSample, bytes]:
        with self.uow_factory() as uow:
            sample = uow.learning.get(sample_id)
            if sample is None:
                raise PolicyViolation("learning sample not found")
            data = self.evidence_store.get(sample.storage_key, expected_sha256=sample.sha256)
            return sample, data

    def get_sample(self, sample_id: str) -> LearningSample:
        with self.uow_factory() as uow:
            sample = uow.learning.get(sample_id)
            if sample is None:
                raise PolicyViolation("learning sample not found")
            return sample

    def update_sample(
        self,
        *,
        actor: Any,
        sample_id: str,
        profile_key: str,
        authenticity: str,
        side: str = "front",
        physical_note_id: str = "",
        serial: str = "",
        note: str = "",
    ) -> LearningSample:
        """Correct a teaching sample's label/metadata (image unchanged, audited)."""
        profile_key = profile_key.strip()
        if not profile_key or len(profile_key) > 64:
            raise PolicyViolation("profile_key is required (max 64 characters)")
        if authenticity not in AUTHENTICITIES:
            raise PolicyViolation(f"authenticity must be one of {sorted(AUTHENTICITIES)}")
        if side not in SIDES:
            raise PolicyViolation("side must be 'front' or 'back'")
        with self.uow_factory() as uow:
            sample = uow.learning.get(sample_id)
            if sample is None:
                raise PolicyViolation("learning sample not found")
            sample.profile_key = profile_key
            sample.authenticity = authenticity
            sample.side = side
            if physical_note_id.strip():
                sample.physical_note_id = physical_note_id.strip()[:128]
            sample.serial = serial.strip()[:64] or None
            sample.note = note.strip()[:2000] or None
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="learning.sample_updated",
                resource_type="learning_sample",
                resource_id=sample.id,
                payload={
                    "profile_key": profile_key,
                    "authenticity": authenticity,
                    "side": side,
                    "physical_note_id": sample.physical_note_id,
                },
            )
            uow.commit()
            return sample

    def delete_sample(self, *, actor: Any, sample_id: str) -> None:
        """Delete a teaching sample; purge its image blob when unreferenced."""
        with self.uow_factory() as uow:
            sample = uow.learning.get(sample_id)
            if sample is None:
                raise PolicyViolation("learning sample not found")
            sha256 = sample.sha256
            storage_key = sample.storage_key
            payload = {
                "profile_key": sample.profile_key,
                "authenticity": sample.authenticity,
                "image_sha256": sha256,
            }
            uow.learning.delete(sample)
            still_referenced = (
                uow.learning.by_sha(sha256) is not None
                or uow.decisions.any_by_image_sha(sha256) is not None
            )
            if not still_referenced:
                uow.evidence_objects.delete_by_shas([sha256])
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="learning.sample_deleted",
                resource_type="learning_sample",
                resource_id=sample_id,
                payload=payload,
            )
            uow.commit()
        if not still_referenced:
            try:
                self.evidence_store.delete(storage_key)
            except Exception:  # noqa: BLE001 - row is gone; blob purge is best-effort
                logger.exception("failed to purge deleted sample blob %s", storage_key)

    # ------------------------------------------------------------------
    def export_dataset(self, *, actor: Any, profile_key: str) -> dict[str, Any]:
        """Write a profile's samples + manifest under the export root; audit honestly."""
        profile_key = profile_key.strip()
        if not profile_key:
            raise PolicyViolation("profile_key is required")

        with self.uow_factory() as uow:
            samples = list(uow.learning.list(profile_key=profile_key, limit=10000))
            creator_names: dict[str, str] = {}
            for sample in samples:
                if sample.created_by not in creator_names:
                    user = uow.users.get(sample.created_by)
                    creator_names[sample.created_by] = user.username if user else sample.created_by

        if not samples:
            raise PolicyViolation(f"no learning samples collected for profile {profile_key}")

        export_root = self.export_root or (
            Path(self.evidence_store.root).parent / "learning-exports"  # type: ignore[attr-defined]
        )
        safe_profile = profile_key.replace(":", "-").replace("/", "-")
        target = export_root / safe_profile
        target.mkdir(parents=True, exist_ok=True)

        manifest_samples = []
        for sample in samples:
            _row, data = self.get_sample_with_image(sample.id)
            suffix = _CONTENT_TYPE_SUFFIX.get(sample.content_type, ".jpg")
            filename = f"{sample.physical_note_id}__{sample.side}_rgb_{sample.id[:8]}{suffix}"
            relative_dir = Path(sample.authenticity)
            (target / relative_dir).mkdir(parents=True, exist_ok=True)
            relative = (relative_dir / filename).as_posix()
            (target / relative).write_bytes(data)
            manifest_samples.append(
                {
                    "id": sample.id,
                    "physical_note_id": sample.physical_note_id,
                    "source_id": "manual-learning-inbox",
                    "profile_key": sample.profile_key,
                    "side": sample.side,
                    "channel": sample.channel,
                    "file_path": relative,
                    "sha256": sample.sha256,
                    "authenticity": sample.authenticity,
                    "label_reference": f"manual-learning:{sample.id}",
                    "label_reviewer": creator_names.get(sample.created_by, sample.created_by),
                    "split": grouped_split(sample.physical_note_id, seed=profile_key),
                    "acquisition_id": "portal-manual-learning",
                    "device_id": "portal-upload",
                    "calibration_id": "manual-learning",
                    "derived_from": None,
                }
            )

        manifest_payload = {
            "schema_version": 1,
            "dataset_id": f"manual-learning-{safe_profile}",
            "version": "1",
            "sources": [
                {
                    "id": "manual-learning-inbox",
                    "owner": "BankNoteAI manual learning inbox",
                    "license_name": "Internal operator-attested training collection",
                    "license_reference": "portal-learn",
                    "commercial_use_authorized": False,
                    "authorization_reference": None,
                }
            ],
            "samples": manifest_samples,
        }
        manifest = DatasetManifest.model_validate(manifest_payload)
        audit = audit_dataset(manifest, target)
        manifest_path = target / "manifest.json"
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        with self.uow_factory() as uow:
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="learning.dataset_exported",
                resource_type="learning_dataset",
                resource_id=profile_key,
                payload={
                    "samples": len(samples),
                    "manifest": str(manifest_path),
                    "integrity_ok": audit["integrity_ok"],
                    "training_metadata_checks_passed": audit["training_metadata_checks_passed"],
                },
            )
            uow.commit()

        return {
            "profile_key": profile_key,
            "samples": len(samples),
            "manifest_path": str(manifest_path),
            "audit": audit,
            "exported_at": _utcnow().isoformat(),
        }


def _decode(data: bytes) -> np.ndarray:
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise PolicyViolation("image is not decodable")
    return image


def sample_summary(sample: LearningSample) -> dict[str, Any]:
    return {
        "id": sample.id,
        "profile_key": sample.profile_key,
        "authenticity": sample.authenticity,
        "side": sample.side,
        "channel": sample.channel,
        "physical_note_id": sample.physical_note_id,
        "serial": sample.serial,
        "ocr_engine": sample.ocr_engine,
        "ocr_preview": (sample.ocr_text or "")[:200] or None,
        "note": sample.note,
        "sha256": sample.sha256,
        "content_type": sample.content_type,
        "created_by": sample.created_by,
        "created_at": sample.created_at.isoformat() if sample.created_at else None,
    }
