"""General-purpose OCR for operator-facing note reading (offline, multilingual).

Two engines are merged:

* **RapidOCR** (bundled PP-OCR models) — primary for Latin/digits; reads the
  serial on the bundled taka fixture at 92% confidence.
* **EasyOCR** (`bn` + `en`, optional dependency) — adds Bengali-script lines
  that RapidOCR cannot read. Its recognizer is present whenever the package
  and models are installed; lines are only merged when they contain Bengali
  script (≥0.30 confidence) or high-confidence English (≥0.70) that does not
  duplicate a RapidOCR line, so degraded images are not polluted with junk.

OCR output is *suggestions for a human teacher* — it never labels training
data by itself. Bengali accuracy on real notes requires properly scanned
high-resolution captures (PLAN Phase 3); the tiny web fixtures bundled in
this repo are below readable resolution for Bengali glyphs.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from .serial import get_ocr_engine

_BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_SERIAL_PATTERN = re.compile(r"[A-Z]{1,3}\d{5,}|\d{6,}")
_EASYOCR_READER = None
_EASYOCR_FAILED = False


def normalize_digits(text: str) -> str:
    """Map Bengali digits to ASCII so serial candidates match across scripts."""
    return text.translate(_BENGALI_DIGITS)


def contains_bengali(text: str) -> bool:
    return any("\u0980" <= char <= "\u09ff" for char in text)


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


def _get_easyocr_reader():
    global _EASYOCR_READER, _EASYOCR_FAILED
    if _EASYOCR_FAILED:
        return None
    if _EASYOCR_READER is None:
        try:  # pragma: no cover - depends on optional package + model cache
            import easyocr

            _EASYOCR_READER = easyocr.Reader(["bn", "en"], gpu=False, verbose=False)
        except Exception:  # noqa: BLE001 - OCR must degrade, never crash the request
            _EASYOCR_FAILED = True
            return None
    return _EASYOCR_READER


def _boxes_overlap(a: list[list[float]], b: list[list[float]]) -> bool:
    if not a or not b:
        return False
    ax0, ay0 = min(p[0] for p in a), min(p[1] for p in a)
    ax1, ay1 = max(p[0] for p in a), max(p[1] for p in a)
    bx0, by0 = min(p[0] for p in b), min(p[1] for p in b)
    bx1, by1 = max(p[0] for p in b), max(p[1] for p in b)
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = ix * iy
    if intersection <= 0:
        return False
    area_a = max((ax1 - ax0) * (ay1 - ay0), 1e-9)
    area_b = max((bx1 - bx0) * (by1 - by0), 1e-9)
    iou = intersection / (area_a + area_b - intersection)
    return iou > 0.3


def _same_text(a: str, b: str) -> bool:
    return normalize_digits(a).strip().upper() == normalize_digits(b).strip().upper()


def merge_ocr_lines(
    primary: list[dict[str, Any]], extra: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge secondary-engine lines into primary lines.

    Bengali-script lines (≥0.30 confidence) replace overlapping Latin lines;
    other secondary lines must clear 0.70 confidence and not overlap an
    existing line. Duplicated text is never repeated.
    """
    merged = list(primary)
    for line in extra:
        text = str(line.get("text", ""))
        if not text.strip():
            continue
        confidence = float(line.get("confidence", 0.0))
        bengali = contains_bengali(text)
        if bengali and confidence < 0.30:
            continue
        if not bengali and confidence < 0.70:
            continue
        if any(_same_text(text, str(existing.get("text", ""))) for existing in merged):
            continue
        overlapping = [
            existing
            for existing in merged
            if _boxes_overlap(existing.get("box") or [], line.get("box") or [])
        ]
        if bengali:
            merged = [existing for existing in merged if existing not in overlapping]
            merged.append(line)
        elif not overlapping:
            merged.append(line)
    merged.sort(
        key=lambda line: (
            min((p[1] for p in line.get("box") or [[0, 0]]), default=0),
            min((p[0] for p in line.get("box") or [[0, 0]]), default=0),
        )
    )
    return merged


def _rapidocr_lines(image_bgr: np.ndarray) -> list[dict[str, Any]]:
    engine = get_ocr_engine()
    if engine is None:
        return []
    try:  # pragma: no cover - depends on the optional OCR runtime/models
        result, _elapse = engine(image_bgr)
    except Exception:  # noqa: BLE001
        return []
    lines = []
    for box, text, score in result or []:
        lines.append(
            {
                "text": str(text),
                "confidence": round(float(score), 4),
                "box": [[round(float(x), 1), round(float(y), 1)] for x, y in box],
                "engine": "rapidocr",
            }
        )
    return lines


def _easyocr_lines(image_bgr: np.ndarray) -> list[dict[str, Any]]:
    reader = _get_easyocr_reader()
    if reader is None:
        return []
    scale = 2.0 if image_bgr.shape[1] < 800 else 1.0
    try:  # pragma: no cover - depends on optional package + model cache
        target = (
            cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale != 1.0
            else image_bgr
        )
        result = reader.readtext(target)
    except Exception:  # noqa: BLE001
        return []
    lines = []
    for box, text, score in result or []:
        lines.append(
            {
                "text": str(text),
                "confidence": round(float(score), 4),
                "box": [[round(float(x) / scale, 1), round(float(y) / scale, 1)] for x, y in box],
                "engine": "easyocr",
            }
        )
    return lines


def run_ocr(image_bgr: np.ndarray) -> dict[str, Any] | None:
    """OCR a whole note image, merging RapidOCR (Latin) + EasyOCR (Bangla/English)."""
    if image_bgr is None or image_bgr.size == 0:
        return None
    lines = merge_ocr_lines(_rapidocr_lines(image_bgr), _easyocr_lines(image_bgr))
    if get_ocr_engine() is None and _get_easyocr_reader() is None:
        return None
    full_text = "\n".join(line["text"] for line in lines)
    engines = sorted({str(line.get("engine", "")) for line in lines if line.get("engine")})
    label = (
        "+".join(name if name != "easyocr" else "easyocr(bn,en)" for name in engines) or "rapidocr"
    )
    return {
        "text": full_text,
        "lines": lines,
        "engine": label,
        "serial_candidates": extract_serial_candidates(full_text),
    }
