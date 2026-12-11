"""Vendor-neutral acquisition contracts. No synthetic production drivers."""

from .base import CaptureDevice, Measurement, acquire_required

__all__ = ["CaptureDevice", "Measurement", "acquire_required"]
