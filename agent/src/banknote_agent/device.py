"""Scanner device adapters.

Mirrors the central ``banknoteai.hardware.CaptureDevice`` contract so a
vendor SDK adapter is a drop-in replacement for the simulator: declared
channels, readiness, one ``capture(channel)`` returning a tz-aware,
calibration-bound measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from . import channels, simulator


class DeviceError(RuntimeError):
    """Scanner could not produce a valid, calibrated measurement."""


@dataclass(frozen=True)
class Measurement:
    channel: str
    data: bytes
    content_type: str
    acquired_at: datetime
    calibration_id: str
    values: dict[str, float] | None = field(default=None)

    def ensure_valid(self) -> None:
        if not self.data:
            raise DeviceError(f"{self.channel}: empty measurement")
        if not self.calibration_id:
            raise DeviceError(f"{self.channel}: missing calibration id")
        if self.acquired_at.tzinfo is None:
            raise DeviceError(f"{self.channel}: timestamp must be timezone-aware")


class CaptureDevice(Protocol):
    serial_number: str
    model: str
    channels: frozenset[str]

    def status(self) -> str: ...
    def capture(self, channel: str) -> Measurement: ...
    def close(self) -> None: ...


def acquire_all(device: CaptureDevice) -> list[Measurement]:
    """Capture every declared channel, rejecting invalid measurements."""
    if device.status() != "OK":
        raise DeviceError("device must report status OK before acquisition")
    results: list[Measurement] = []
    for channel in channels.ALL_CHANNELS:
        if channel not in device.channels:
            continue
        measurement = device.capture(channel)
        if measurement.channel != channel:
            raise DeviceError(f"device returned {measurement.channel} for {channel}")
        measurement.ensure_valid()
        results.append(measurement)
    if not results:
        raise DeviceError("device declared no channels")
    return results


class SimulatedDevice:
    """Deterministic no-hardware scanner for development and CI.

    Optionally replays real fixture photos for the two RGB channels
    (``fixture_dir``); UV/IR/transmitted and numeric channels are always
    synthesised deterministically.
    """

    def __init__(
        self,
        serial_number: str = "SIM-0001",
        *,
        fixture_dir: Path | None = None,
        calibration_id: str = "SIM-CAL-001",
    ) -> None:
        self.serial_number = serial_number
        self.model = "simulated"
        self.channels = frozenset(channels.ALL_CHANNELS)
        self._fixtures = simulator.fixture_images(fixture_dir)
        self._calibration_id = calibration_id
        self._counter = 0

    def status(self) -> str:
        return "OK"

    def capture(self, channel: str) -> Measurement:
        if channel not in self.channels:
            raise DeviceError(f"simulated device has no channel {channel!r}")
        self._counter += 1
        now = datetime.now(UTC)
        if channel in channels.NUMERIC_CHANNELS:
            values = simulator.measurements(channel, self._counter)
            return Measurement(
                channel=channel,
                data=simulator.measurements_payload(values),
                content_type="application/json",
                acquired_at=now,
                calibration_id=self._calibration_id,
                values=values,
            )
        if channel in (channels.RGB_FRONT, channels.RGB_BACK) and self._fixtures:
            index = (self._counter + (0 if channel == channels.RGB_FRONT else 1)) % len(
                self._fixtures
            )
            path = self._fixtures[index]
            content_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            return Measurement(
                channel=channel,
                data=path.read_bytes(),
                content_type=content_type,
                acquired_at=now,
                calibration_id=self._calibration_id,
            )
        return Measurement(
            channel=channel,
            data=simulator.pattern_image(channel, self._counter),
            content_type="image/png",
            acquired_at=now,
            calibration_id=self._calibration_id,
        )

    def close(self) -> None:
        return None


class SdkStubDevice:
    """Placeholder for a vendor SDK adapter (PLAN P1).

    Real adapters (e.g. Masterwork NC71CDS LAN/SDK, ITL NV200-class REST)
    subclass this shape: open the vendor transport in ``__init__``, map
    vendor callbacks to ``capture(channel)``, and bind the active
    calibration id. Until a qualified device + SDK are available this
    stub fails loudly instead of fabricating measurements.
    """

    def __init__(self, serial_number: str = "SDK-0001", model: str = "vendor-sdk") -> None:
        self.serial_number = serial_number
        self.model = model
        self.channels = frozenset(channels.ALL_CHANNELS)

    def status(self) -> str:
        raise DeviceError(
            "vendor SDK adapter is not installed; see AGENT_SOLUTION_PLAN.md P1 "
            "(install the device SDK and implement SdkStubDevice.capture)"
        )

    def capture(self, channel: str) -> Measurement:
        raise DeviceError(f"no vendor driver for channel {channel!r}")

    def close(self) -> None:
        return None
