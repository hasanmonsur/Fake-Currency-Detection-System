"""Deterministic synthetic scanner data (development / CI / fault drills).

Frames are generated with a tiny stdlib PNG encoder so the agent needs no
third-party packages. Patterns differ per channel (colour/brightness/bands)
so channel mix-ups are visible in bundle audits. Numeric readings are
seeded per capture counter, so runs are reproducible.
"""

from __future__ import annotations

import json
import random
import struct
import zlib
from pathlib import Path

from . import channels

_CHANNEL_BASE: dict[str, tuple[int, int, int]] = {
    channels.RGB_FRONT: (214, 186, 142),
    channels.RGB_BACK: (196, 178, 150),
    channels.UV: (42, 22, 86),
    channels.INFRARED: (128, 128, 128),
    channels.TRANSMITTED: (232, 226, 196),
}


def encode_png(width: int, height: int, rgb: bytes) -> bytes:
    """Encode raw RGB8 rows as a PNG (filter 0 per scanline)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    stride = width * 3
    scanlines = b"".join(b"\x00" + rgb[y * stride : (y + 1) * stride] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(scanlines, 6))
        + chunk(b"IEND", b"")
    )


def pattern_image(channel: str, seed: int, width: int = 640, height: int = 320) -> bytes:
    """Channel-specific synthetic note-like frame as PNG bytes."""
    channel_seed = sum((i + 1) * ord(c) for i, c in enumerate(channel))
    rng = random.Random(seed * 1000 + channel_seed)
    base = _CHANNEL_BASE.get(channel, (180, 180, 180))
    pixels = bytearray(bytes(base) * (width * height))
    rects = []
    for _ in range(7):
        x = rng.randrange(0, max(width - 160, 1))
        y = rng.randrange(0, max(height - 60, 1))
        w = rng.randrange(60, 200)
        h = rng.randrange(20, 70)
        color = (rng.randrange(0, 255), rng.randrange(0, 255), rng.randrange(0, 255))
        rects.append((x, y, w, h, color))
    for x, y, w, h, color in rects:
        row_bytes = bytes(color) * min(w, width - x)
        for yy in range(y, min(y + h, height)):
            start = (yy * width + x) * 3
            pixels[start : start + len(row_bytes)] = row_bytes
    # A dark serial-like band near the bottom, position seeded per capture.
    band_y = height - 40 - rng.randrange(0, 20)
    band = bytes((30, 30, 30)) * width
    start = band_y * width * 3
    pixels[start : start + len(band)] = band
    return encode_png(width, height, bytes(pixels))


def measurements(channel: str, seed: int) -> dict[str, float]:
    """Deterministic numeric readings for MAGNETIC / THICKNESS."""
    rng = random.Random(seed * 7919 + len(channel))
    if channel == channels.MAGNETIC:
        return {"peak": round(rng.uniform(28.0, 52.0), 2), "rms": round(rng.uniform(2.0, 6.0), 2)}
    if channel == channels.THICKNESS:
        mean = rng.uniform(84.0, 102.0)
        return {
            "mean_um": round(mean, 2),
            "min_um": round(mean - rng.uniform(3.0, 9.0), 2),
            "max_um": round(mean + rng.uniform(3.0, 9.0), 2),
        }
    raise ValueError(f"no numeric measurements for image channel {channel!r}")


def measurements_payload(values: dict[str, float]) -> bytes:
    return json.dumps(values, sort_keys=True).encode("utf-8")


def fixture_images(fixture_dir: Path | None) -> list[Path]:
    if fixture_dir is None or not fixture_dir.is_dir():
        return []
    return sorted(
        p
        for p in fixture_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
