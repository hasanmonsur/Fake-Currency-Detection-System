from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from ..domain.enums import CaptureChannel, DeviceStatus
from ..domain.errors import DeviceError


@dataclass(frozen=True)
class Measurement:
    channel: CaptureChannel
    data: bytes
    content_type: str
    acquired_at: datetime
    calibration_id: str


class CaptureDevice(Protocol):
    serial_number: str
    channels: frozenset[CaptureChannel]

    def status(self) -> DeviceStatus: ...
    def capture(self, channel: CaptureChannel) -> Measurement: ...
    def close(self) -> None: ...


def acquire_required(
    device: CaptureDevice, channels: tuple[CaptureChannel, ...]
) -> tuple[Measurement, ...]:
    """Collect actual measurements, rejecting absent, mismatched or uncalibrated data."""
    if device.status() != DeviceStatus.OK:
        raise DeviceError("device must be ready before acquisition")
    if set(channels) - device.channels:
        raise DeviceError("device lacks required acquisition channels")
    results = []
    for channel in dict.fromkeys(channels):
        measured = device.capture(channel)
        if measured.channel != channel or not measured.data or not measured.calibration_id:
            raise DeviceError("device returned invalid or uncalibrated measurement")
        if measured.acquired_at.tzinfo is None:
            raise DeviceError("measurement timestamp must include a timezone")
        results.append(measured)
    return tuple(results)
