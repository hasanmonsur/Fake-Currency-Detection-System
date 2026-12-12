"""Capture channels (mirrors banknoteai.domain.enums.CaptureChannel)."""

from __future__ import annotations

RGB_FRONT = "RGB_FRONT"
RGB_BACK = "RGB_BACK"
UV = "UV"
INFRARED = "INFRARED"
TRANSMITTED = "TRANSMITTED"
MAGNETIC = "MAGNETIC"
THICKNESS = "THICKNESS"

IMAGE_CHANNELS: tuple[str, ...] = (RGB_FRONT, RGB_BACK, UV, INFRARED, TRANSMITTED)
NUMERIC_CHANNELS: tuple[str, ...] = (MAGNETIC, THICKNESS)
ALL_CHANNELS: tuple[str, ...] = IMAGE_CHANNELS + NUMERIC_CHANNELS
