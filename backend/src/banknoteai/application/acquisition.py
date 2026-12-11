"""Capture session lifecycle and evidence ingestion."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import cv2

from ..domain.enums import CaptureChannel, DeviceStatus
from ..domain.errors import DeviceError, NotAuthorizedError, PolicyViolation
from ..infrastructure.db.models import CaptureFrame, CaptureSession, EvidenceObject
from .ports import EvidenceStorePort, ProfileProviderPort, UnitOfWork

UowFactory = Callable[[], UnitOfWork]


@dataclass(frozen=True, slots=True)
class FrameUpload:
    channel: CaptureChannel
    data: bytes
    content_type: str = "image/jpeg"

    @property
    def size(self) -> int:
        return len(self.data)


#: Channels whose measurements are numeric sensor values, not images. They are
#: transported as canonical JSON evidence, never forced through the image path.
MEASUREMENT_CHANNELS = frozenset({CaptureChannel.MAGNETIC, CaptureChannel.THICKNESS})
MEASUREMENT_MAX_FIELDS = 32
MEASUREMENT_MAX_BYTES = 64 * 1024


class AcquisitionService:
    def __init__(
        self,
        uow_factory: UowFactory,
        profiles: ProfileProviderPort,
        evidence_store: EvidenceStorePort,
        *,
        max_upload_bytes: int = 25 * 1024 * 1024,
        allowed_image_types: Sequence[str] = (
            "image/jpeg",
            "image/png",
            "image/webp",
            "image/tiff",
        ),
    ) -> None:
        self.uow_factory = uow_factory
        self.profiles = profiles
        self.evidence_store = evidence_store
        self.max_upload_bytes = max_upload_bytes
        self.allowed_image_types = set(allowed_image_types)

    # ------------------------------------------------------------------
    def start_session(
        self, *, operator: Any, device: Any, profile_key: str | None
    ) -> CaptureSession:
        if device.status in (DeviceStatus.ERROR, DeviceStatus.OFFLINE):
            raise DeviceError(f"device {device.serial_number} is not available")
        if profile_key is not None and self.profiles.get(profile_key) is None:
            raise PolicyViolation(f"unsupported currency profile {profile_key!r}")
        with self.uow_factory() as uow:
            capture = uow.sessions.add(
                CaptureSession(
                    device_id=device.id,
                    operator_id=operator.id,
                    profile_key=profile_key,
                    status="OPEN",
                )
            )
            uow.audit.append(
                actor=operator.username,
                actor_role=operator.role,
                action="capture.session_started",
                resource_type="capture_session",
                resource_id=capture.id,
                payload={"device_id": device.id, "profile_key": profile_key or ""},
            )
            uow.commit()
            return capture

    # ------------------------------------------------------------------
    def add_frame(
        self,
        *,
        session_id: str,
        operator: Any,
        upload: FrameUpload,
    ) -> CaptureFrame:
        if upload.size == 0 or upload.size > self.max_upload_bytes:
            raise PolicyViolation(
                f"frame size {upload.size} outside permitted range (0, {self.max_upload_bytes}]"
            )
        if upload.content_type not in self.allowed_image_types:
            raise PolicyViolation(f"unsupported content type {upload.content_type!r}")

        width, height = _image_dimensions(upload.data, upload.content_type)
        stored = self.evidence_store.put(upload.data, content_type=upload.content_type)

        with self.uow_factory() as uow:
            capture = uow.sessions.get(session_id)
            if capture is None:
                raise PolicyViolation("unknown capture session")
            if capture.operator_id != operator.id and operator.role not in ("ADMIN", "SERVICE"):
                raise NotAuthorizedError("session belongs to another operator")
            device = uow.devices.get(capture.device_id)
            if device is None or str(upload.channel) not in device.channels:
                raise PolicyViolation("device does not support this capture channel")
            if capture.status != "OPEN":
                raise PolicyViolation(f"session is {capture.status}")
            if any(f.channel == str(upload.channel) for f in uow.frames.for_session(session_id)):
                raise PolicyViolation(f"channel {upload.channel} has already been captured")

            if uow.evidence_objects.by_sha(stored.sha256) is None:
                uow.evidence_objects.add(
                    EvidenceObject(
                        sha256=stored.sha256,
                        storage_key=stored.storage_key,
                        content_type=stored.content_type,
                        size_bytes=stored.size_bytes,
                        encrypted=stored.encrypted,
                    )
                )
            frame = uow.frames.add(
                CaptureFrame(
                    session_id=session_id,
                    channel=str(upload.channel),
                    sha256=stored.sha256,
                    storage_key=stored.storage_key,
                    content_type=stored.content_type,
                    width=width,
                    height=height,
                )
            )
            uow.audit.append(
                actor=operator.username,
                actor_role=operator.role,
                action="capture.frame_added",
                resource_type="capture_session",
                resource_id=session_id,
                payload={
                    "channel": str(upload.channel),
                    "sha256": stored.sha256,
                    "size_bytes": stored.size_bytes,
                },
            )
            uow.commit()
            return frame

    # ------------------------------------------------------------------
    def add_measurement(
        self,
        *,
        session_id: str,
        operator: Any,
        channel: CaptureChannel,
        values: Mapping[str, float],
        calibration_id: str,
    ) -> CaptureFrame:
        """Ingest a numeric sensor measurement (magnetic/thickness) as JSON evidence."""
        if channel not in MEASUREMENT_CHANNELS:
            raise PolicyViolation(
                f"channel {channel} carries images; use the frame endpoint instead"
            )
        if not calibration_id or not calibration_id.strip():
            raise PolicyViolation("calibration_id is required for sensor measurements")
        if not values or len(values) > MEASUREMENT_MAX_FIELDS:
            raise PolicyViolation(
                f"measurement must contain 1..{MEASUREMENT_MAX_FIELDS} numeric fields"
            )
        clean: dict[str, float] = {}
        for key, value in values.items():
            if not isinstance(key, str) or not key or len(key) > 64:
                raise PolicyViolation(f"invalid measurement field name: {key!r}")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise PolicyViolation(f"measurement field {key!r} is not numeric") from exc
            if not math.isfinite(numeric):
                raise PolicyViolation(f"measurement field {key!r} must be finite")
            clean[key] = numeric

        payload = {
            "channel": str(channel),
            "values": clean,
            "calibration_id": calibration_id.strip(),
            "acquired_at": datetime.now(UTC).isoformat(),
        }
        data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(data) > MEASUREMENT_MAX_BYTES:
            raise PolicyViolation("measurement payload exceeds size limit")
        stored = self.evidence_store.put(data, content_type="application/json")

        with self.uow_factory() as uow:
            capture = uow.sessions.get(session_id)
            if capture is None:
                raise PolicyViolation("unknown capture session")
            if capture.operator_id != operator.id and operator.role not in ("ADMIN", "SERVICE"):
                raise NotAuthorizedError("session belongs to another operator")
            device = uow.devices.get(capture.device_id)
            if device is None or str(channel) not in device.channels:
                raise PolicyViolation("device does not support this capture channel")
            if capture.status != "OPEN":
                raise PolicyViolation(f"session is {capture.status}")
            if any(f.channel == str(channel) for f in uow.frames.for_session(session_id)):
                raise PolicyViolation(f"channel {channel} has already been captured")

            if uow.evidence_objects.by_sha(stored.sha256) is None:
                uow.evidence_objects.add(
                    EvidenceObject(
                        sha256=stored.sha256,
                        storage_key=stored.storage_key,
                        content_type=stored.content_type,
                        size_bytes=stored.size_bytes,
                        encrypted=stored.encrypted,
                    )
                )
            frame = uow.frames.add(
                CaptureFrame(
                    session_id=session_id,
                    channel=str(channel),
                    sha256=stored.sha256,
                    storage_key=stored.storage_key,
                    content_type=stored.content_type,
                    width=0,
                    height=0,
                )
            )
            uow.audit.append(
                actor=operator.username,
                actor_role=operator.role,
                action="capture.measurement_added",
                resource_type="capture_session",
                resource_id=session_id,
                payload={
                    "channel": str(channel),
                    "sha256": stored.sha256,
                    "calibration_id": calibration_id.strip(),
                    "fields": sorted(clean),
                },
            )
            uow.commit()
            return frame

    # ------------------------------------------------------------------
    def complete(self, *, session_id: str, operator: Any) -> CaptureSession:
        with self.uow_factory() as uow:
            capture = uow.sessions.get(session_id)
            if capture is None:
                raise PolicyViolation("unknown capture session")
            if capture.operator_id != operator.id and operator.role not in ("ADMIN", "SERVICE"):
                raise NotAuthorizedError("session belongs to another operator")
            if capture.status != "OPEN":
                raise PolicyViolation("only an open capture may be completed")
            frames = uow.frames.for_session(session_id)
            profile = self.profiles.get(capture.profile_key) if capture.profile_key else None
            required = set(str(c) for c in profile.required_channels) if profile else {"RGB_FRONT"}
            if required - {f.channel for f in frames}:
                raise PolicyViolation("required capture channels are missing")
            uow.sessions.commit(capture, status="CAPTURED")
            uow.audit.append(
                actor=operator.username,
                actor_role=operator.role,
                action="capture.session_completed",
                resource_type="capture_session",
                resource_id=session_id,
                payload={"frames": len(uow.frames.for_session(session_id))},
            )
            uow.commit()
            return capture


def _image_dimensions(data: bytes, content_type: str) -> tuple[int, int]:
    try:
        import numpy as np

        buffer = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        image = None
    if image is None:
        raise PolicyViolation("frame is not a decodable image")
    return int(image.shape[1]), int(image.shape[0])
