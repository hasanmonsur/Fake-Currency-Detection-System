"""General-purpose OCR for operator-facing note reading (offline RapidOCR).

Used by the Manual Learn workflow: any scanned/uploaded note image is OCR'd,
all detected lines (with confidences and boxes) are shown to the operator,
serial-like candidates are highlighted, and the human decides the label.
OCR output is *suggestions for a human teacher* — it never labels training
data by itself.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .serial import get_ocr_engine

_BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_SERIAL_PATTERN = re.compile(r"[A-Z]{1,3}\d{5,}|\d{6,}")


def normalize_digits(text: str) -> str:
    """Map Bengali digits to ASCII so serial candidates match across scripts."""
    return text.translate(_BENGALI_DIGITS)


def extract_serial_candidates(text: str, *, limit: int = 10) -> list[str]:
    normalized = normalize_digits(text).upper()
    seen: list[str] = []
    for match in _SERIAL_PATTERN.findall(normalized):
        candidate = match.strip()
        if candidate and candidate not in seen:
            seen.append(candidate)
        if len(seen) >= limit:
            break
    return seen


def run_ocr(image_bgr: np.ndarray) -> dict[str, Any] | None:
    """OCR a whole note image. Returns None when no OCR engine is available."""
    engine = get_ocr_engine()
    if engine is None:
        return None
    try:  # pragma: no cover - depends on the optional OCR runtime/models
        result, _elapse = engine(image_bgr)
    except Exception:  # noqa: BLE001 - OCR must degrade to unavailable, never crash the request
        return None
    lines: list[dict[str, Any]] = []
    for box, text, score in result or []:
        points = [[round(float(x), 1), round(float(y), 1)] for x, y in box]
        lines.append(
            {
                "text": str(text),
                "confidence": round(float(score), 4),
                "box": points,
            }
        )
    lines.sort(key=lambda line: (min(p[1] for p in line["box"]), min(p[0] for p in line["box"])))
    full_text = "\n".join(line["text"] for line in lines)
    return {
        "text": full_text,
        "lines": lines,
        "engine": "rapidocr",
        "serial_candidates": extract_serial_candidates(full_text),
    }
