"""Capture bundle writer: data file + image files per note (see plan §5)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import channels
from .device import Measurement

BUNDLE_SCHEMA = "banknoteai-agent/bundle@1"
_EXTENSION = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/tiff": "tif"}


@dataclass(frozen=True)
class Bundle:
    session_id: str
    bundle_dir: Path
    manifest: dict


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_bundle(
    root: Path,
    *,
    device_serial: str,
    device_model: str,
    adapter: str,
    profile_key: str,
    measurements: list[Measurement],
) -> Bundle:
    """Write one note's bundle atomically under ``root/new/<session_id>/``."""
    now = datetime.now(UTC)
    session_id = now.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    new_dir = root / "new"
    staging = new_dir / (session_id + ".tmp-" + uuid.uuid4().hex[:6])
    final_dir = new_dir / session_id
    images_dir = staging / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    channel_entries: dict[str, dict] = {}
    numeric: dict[str, dict[str, float]] = {}
    for measurement in measurements:
        acquired = measurement.acquired_at.astimezone(UTC).isoformat()
        if measurement.channel in channels.NUMERIC_CHANNELS:
            values = measurement.values
            if values is None:
                values = json.loads(measurement.data.decode("utf-8"))
            numeric[measurement.channel] = {str(k): float(v) for k, v in values.items()}
            channel_entries[measurement.channel] = {
                "measurement_file": "measurements.json",
                "field": measurement.channel,
                "calibration_id": measurement.calibration_id,
                "acquired_at": acquired,
            }
        else:
            ext = _EXTENSION.get(measurement.content_type, "bin")
            filename = f"{measurement.channel}.{ext}"
            (images_dir / filename).write_bytes(measurement.data)
            channel_entries[measurement.channel] = {
                "file": f"images/{filename}",
                "sha256": _sha256(measurement.data),
                "content_type": measurement.content_type,
                "calibration_id": measurement.calibration_id,
                "acquired_at": acquired,
            }

    (staging / "measurements.json").write_text(
        json.dumps(numeric, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "session_id": session_id,
        "captured_at": now.astimezone(UTC).isoformat(),
        "device": {
            "serial_number": device_serial,
            "model": device_model,
            "adapter": adapter,
        },
        "profile_key": profile_key,
        "channels": channel_entries,
        "measurements": numeric,
        "central": {"session_id": None, "decision_id": None, "result": None},
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(staging, final_dir)
    return Bundle(session_id=session_id, bundle_dir=final_dir, manifest=manifest)


def mark_done(root: Path, session_id: str, central_receipt: dict) -> Path:
    """Record the central receipt in the manifest and move ``new/`` → ``done/``."""
    source = root / "new" / session_id
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("central", {}).update(central_receipt)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    destination = root / "done" / session_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))
    return destination


def pending_bundles(root: Path) -> list[Path]:
    new_dir = root / "new"
    if not new_dir.is_dir():
        return []
    return sorted(p for p in new_dir.iterdir() if p.is_dir() and (p / "manifest.json").is_file())


def load_pending_measurements(bundle_dir: Path) -> tuple[dict, list[Measurement]]:
    """Rebuild measurements from a spooled bundle (for --retry-pending)."""
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    numeric = json.loads((bundle_dir / "measurements.json").read_text(encoding="utf-8"))
    rebuilt: list[Measurement] = []
    for channel, entry in manifest.get("channels", {}).items():
        acquired = datetime.fromisoformat(entry.get("acquired_at", "1970-01-01T00:00:00+00:00"))
        if channel in channels.NUMERIC_CHANNELS:
            values = {str(k): float(v) for k, v in numeric.get(channel, {}).items()}
            rebuilt.append(
                Measurement(
                    channel=channel,
                    data=json.dumps(values, sort_keys=True).encode("utf-8"),
                    content_type="application/json",
                    acquired_at=acquired,
                    calibration_id=str(entry.get("calibration_id", "")),
                    values=values,
                )
            )
        else:
            data = (bundle_dir / entry["file"]).read_bytes()
            rebuilt.append(
                Measurement(
                    channel=channel,
                    data=data,
                    content_type=str(entry.get("content_type", "application/octet-stream")),
                    acquired_at=acquired,
                    calibration_id=str(entry.get("calibration_id", "")),
                )
            )
    return manifest, rebuilt
