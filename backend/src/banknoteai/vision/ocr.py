"""General-purpose OCR for operator-facing note reading (offline, multilingual).

Engines and accuracy strategy:

* **RapidOCR** (bundled PP-OCR models) — Latin/digits primary engine.
* **EasyOCR** (`bn`+`en`, optional dependency) — adds Bengali-script lines.
* **Multi-pass consensus** — RapidOCR runs at several scales (and a CLAHE
  contrast pass for small images); lines from all passes/engines are clustered
  by bounding-box overlap and the majority text wins (ties broken by summed
  confidence). Singleton low-confidence clusters are dropped as junk. This
  fixes the classic small-image errors (e.g. ``5100`` for ``500``, stray
  ``G00`` fragments) that single-pass OCR produces on web-sized fixtures.
* **Denomination suggestions** — digit tokens are snapped to known BDT
  denominations only when the edit-distance-1 candidate is *unique*; the raw
  text is never silently rewritten, suggestions are shown to the operator.
* **Serial candidates** accept Latin or Bengali letter prefixes and Bengali
  digits (normalized to ASCII).

OCR output is *suggestions for a human teacher* — it never labels training
data by itself. Accuracy on real notes still requires properly scanned
high-resolution captures (PLAN Phase 3).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import cv2
import numpy as np

from .serial import get_ocr_engine

_BENGALI_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_SERIAL_PATTERN = re.compile(r"(?:[A-Z]{1,3}|[\u0980-\u09ff]{1,3})\d{5,}|\d{5,}")
_EASYOCR_READER = None
_EASYOCR_FAILED = False

BDT_DENOMINATIONS = (1, 2, 5, 10, 20, 50, 60, 100, 200, 500, 1000)  # 60 = 2012 commemorative


def normalize_digits(text: str) -> str:
    """Map Bengali digits to ASCII so serial candidates match across scripts."""
    return text.translate(_BENGALI_DIGITS)


def contains_bengali(text: str) -> bool:
    return any("\u0980" <= char <= "\u09ff" for char in text)


def extract_serial_candidates(text: str, *, limit: int = 10) -> list[str]:
    normalized = normalize_digits(text).upper()
    seen: list[str] = []
    for match in _SERIAL_PATTERN.finditer(normalized):
        candidate = re.sub(r"\s+", "", match.group(0)).strip()
        if candidate and candidate not in seen:
            seen.append(candidate)
        if len(seen) >= limit:
            break
    return seen


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def suggest_denominations(text: str) -> list[dict[str, Any]]:
    """Snap digit tokens to known BDT denominations when the match is unambiguous.

    Transparent by design: returns {raw, suggested, exact} suggestions for the
    operator; the original OCR text is never mutated.
    """
    normalized = normalize_digits(text)
    suggestions: list[dict[str, Any]] = []
    for token in dict.fromkeys(re.findall(r"\d+", normalized)):
        value = int(token)
        if value in BDT_DENOMINATIONS:
            suggestions.append({"raw": token, "suggested": value, "exact": True})
            continue
        if len(token) < 3:
            continue
        candidates = [d for d in BDT_DENOMINATIONS if levenshtein(token, str(d)) == 1]
        if len(candidates) == 1:
            suggestions.append({"raw": token, "suggested": candidates[0], "exact": False})
    return suggestions[:10]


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
    """Merge secondary-engine lines into primary lines (kept for compatibility).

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


def consensus_merge(all_lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster lines by box overlap across passes and pick the majority text.

    Each cluster contributes one line: the most frequent normalized text
    (ties broken by summed confidence), confidence = max confidence among
    lines carrying that text, agreement = cluster size. Singleton clusters
    below 0.35 confidence are dropped as junk.
    """
    clusters: list[list[dict[str, Any]]] = []
    for line in sorted(all_lines, key=lambda item: -float(item.get("confidence", 0.0))):
        box = line.get("box") or []
        placed = False
        for cluster in clusters:
            if any(_boxes_overlap(box, member.get("box") or []) for member in cluster):
                cluster.append(line)
                placed = True
                break
        if not placed:
            clusters.append([line])

    merged: list[dict[str, Any]] = []
    total_clusters = len(clusters)
    for cluster in clusters:
        counts: Counter[str] = Counter()
        conf_sum: dict[str, float] = {}
        representative: dict[str, dict[str, Any]] = {}
        bengali_keys: set[str] = set()
        for member in cluster:
            raw_text = str(member.get("text", ""))
            key = normalize_digits(raw_text).strip().upper()
            if not key:
                continue
            counts[key] += 1
            conf_sum[key] = conf_sum.get(key, 0.0) + float(member.get("confidence", 0.0))
            if contains_bengali(raw_text) and float(member.get("confidence", 0.0)) >= 0.4:
                bengali_keys.add(key)
            current = representative.get(key)
            if current is None or float(member.get("confidence", 0.0)) > float(
                current.get("confidence", 0.0)
            ):
                representative[key] = member
        if not counts:
            continue
        # Script-aware choice: a Bengali-script read (e.g. bn recognizer reading
        # Bengali serial digits) beats Latin misreads of the same glyphs, even
        # when the Latin reading won more passes.
        pool = [key for key in counts if key in bengali_keys] or list(counts)
        best_text = max(pool, key=lambda key: (counts[key], conf_sum[key]))
        chosen = representative[best_text]
        agreement = counts[best_text]
        confidence = float(chosen.get("confidence", 0.0))
        # Singleton junk lines (ornaments misread once) are dropped when the
        # page yielded several clusters; genuine single-pass lines at high
        # confidence (e.g. the Bengali denomination line) survive.
        if agreement == 1 and confidence < 0.35 and len(all_lines) > 1:
            continue
        if agreement == 1 and confidence < 0.75 and total_clusters >= 3:
            continue
        merged.append(
            {
                "text": str(chosen.get("text", "")),
                "confidence": round(confidence, 4),
                "box": chosen.get("box") or [],
                "engine": str(chosen.get("engine", "")),
                "agreement": agreement,
                "cluster_size": len(cluster),
                "variants": sorted(
                    {str(m.get("text", "")) for m in cluster if str(m.get("text", "")).strip()}
                ),
            }
        )
    merged.sort(
        key=lambda line: (
            min((p[1] for p in line.get("box") or [[0, 0]]), default=0),
            min((p[0] for p in line.get("box") or [[0, 0]]), default=0),
        )
    )
    return merged


def _scale_image(image: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _rapidocr_passes(image_bgr: np.ndarray) -> list[dict[str, Any]]:
    engine = get_ocr_engine()
    if engine is None:
        return []
    width = image_bgr.shape[1]
    scales = [1.0, 2.0, 3.0] if width < 800 else [1.0, 2.0] if width < 1600 else [1.0]
    lines: list[dict[str, Any]] = []
    for scale in scales:
        try:  # pragma: no cover - depends on the optional OCR runtime/models
            result, _elapse = engine(_scale_image(image_bgr, scale))
        except Exception:  # noqa: BLE001
            continue
        for box, text, score in result or []:
            lines.append(
                {
                    "text": str(text),
                    "confidence": round(float(score), 4),
                    "box": [
                        [round(float(x) / scale, 1), round(float(y) / scale, 1)] for x, y in box
                    ],
                    "engine": "rapidocr",
                }
            )
    # CLAHE contrast pass helps faded/low-contrast print on small images.
    if width < 1200:
        try:  # pragma: no cover - depends on the optional OCR runtime/models
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
            result, _elapse = engine(_scale_image(enhanced, 2.0))
            for box, text, score in result or []:
                lines.append(
                    {
                        "text": str(text),
                        "confidence": round(float(score), 4),
                        "box": [
                            [round(float(x) / 2.0, 1), round(float(y) / 2.0, 1)] for x, y in box
                        ],
                        "engine": "rapidocr",
                    }
                )
        except Exception:  # noqa: BLE001
            pass
    # Tile passes: serial/denomination print is small; OCR'ing overlapping
    # upscaled tiles gives the consensus pool independent reads of each region.
    # Only needed when the whole frame is small — larger scans resolve glyphs
    # in the standard scale passes.
    if width < 500:
        try:  # pragma: no cover - depends on the optional OCR runtime/models
            height = image_bgr.shape[0]
            tile_w, tile_h = max(width // 2, 16), max(height // 2, 16)
            for y0 in (0, height // 4, height // 2):
                for x0 in (0, width // 4, width // 2):
                    crop = image_bgr[y0 : y0 + tile_h, x0 : x0 + tile_w]
                    if crop.size == 0:
                        continue
                    scale = max(1.0, 600.0 / max(crop.shape[1], 1))
                    result, _elapse = engine(_scale_image(crop, scale))
                    for box, text, score in result or []:
                        lines.append(
                            {
                                "text": str(text),
                                "confidence": round(float(score), 4),
                                "box": [
                                    [
                                        round(float(x) / scale + x0, 1),
                                        round(float(y) / scale + y0, 1),
                                    ]
                                    for x, y in box
                                ],
                                "engine": "rapidocr",
                            }
                        )
        except Exception:  # noqa: BLE001
            pass
    # Corner passes: denomination numerals live in the corners and are tiny on
    # web-sized fixtures; dedicated upscaled corner crops give them clean reads.
    if width < 800:
        try:  # pragma: no cover - depends on the optional OCR runtime/models
            height = image_bgr.shape[0]
            cw, ch = max(width // 3, 16), max(height // 3, 16)
            for y0 in (0, height - ch):
                for x0 in (0, width - cw):
                    crop = image_bgr[y0 : y0 + ch, x0 : x0 + cw]
                    if crop.size == 0:
                        continue
                    scale = max(1.0, 400.0 / max(crop.shape[1], 1))
                    result, _elapse = engine(_scale_image(crop, scale))
                    for box, text, score in result or []:
                        lines.append(
                            {
                                "text": str(text),
                                "confidence": round(float(score), 4),
                                "box": [
                                    [
                                        round(float(x) / scale + x0, 1),
                                        round(float(y) / scale + y0, 1),
                                    ]
                                    for x, y in box
                                ],
                                "engine": "rapidocr",
                            }
                        )
        except Exception:  # noqa: BLE001
            pass
    return lines


def _easyocr_lines(image_bgr: np.ndarray) -> list[dict[str, Any]]:
    reader = _get_easyocr_reader()
    if reader is None:
        return []
    lines: list[dict[str, Any]] = []

    def _collect(crop: np.ndarray, offset_x: float, offset_y: float, scale: float) -> None:
        try:  # pragma: no cover - depends on optional package + model cache
            result = reader.readtext(_scale_image(crop, scale))
        except Exception:  # noqa: BLE001
            return
        for box, text, score in result or []:
            lines.append(
                {
                    "text": str(text),
                    "confidence": round(float(score), 4),
                    "box": [
                        [
                            round(float(x) / scale + offset_x, 1),
                            round(float(y) / scale + offset_y, 1),
                        ]
                        for x, y in box
                    ],
                    "engine": "easyocr",
                }
            )

    # Whole-image pass (2x for small scans).
    _collect(image_bgr, 0.0, 0.0, 2.0 if image_bgr.shape[1] < 800 else 1.0)
    # Half-image passes at higher magnification: serial/denomination print is
    # small; the bn recognizer needs glyphs it can actually resolve.
    if image_bgr.shape[1] < 500:
        height = image_bgr.shape[0]
        _collect(image_bgr[height // 2 :], 0.0, height / 2.0, 3.0)
        _collect(image_bgr[: height // 2], 0.0, 0.0, 3.0)
    return lines


def _apply_easyocr_policy(
    primary: list[dict[str, Any]], easy: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Gate EasyOCR lines before consensus: Bengali ≥0.30 kept, English ≥0.70 kept."""
    kept = []
    for line in easy:
        confidence = float(line.get("confidence", 0.0))
        if contains_bengali(str(line.get("text", ""))):
            if confidence >= 0.30:
                kept.append(line)
        elif confidence >= 0.70:
            kept.append(line)
    return primary + kept


def _shared_digit_suffix(variants: list[str], *, min_length: int = 6) -> str | None:
    """Longest digit suffix shared by at least two readings of the same region.

    Latin recognizers systematically misread Bengali serial prefixes as extra
    leading digits (e.g. 71359147 for a Bengali-letter prefix + 1359147);
    independent passes still agree on the digit core, which surfaces here as
    an operator-selectable candidate without rewriting the raw line.
    """
    digit_strings = []
    for variant in variants:
        digits = re.sub(r"\D", "", normalize_digits(variant))
        if len(digits) >= min_length:
            digit_strings.append(digits)
    if len(digit_strings) < 2:
        return None
    counts: Counter[str] = Counter()
    for digits in digit_strings:
        for length in range(min_length, len(digits) + 1):
            counts[digits[-length:]] += 1
    shared = [suffix for suffix, count in counts.items() if count >= 2]
    if not shared:
        return None
    # Agreement first: the true digit core is usually read by more passes than
    # any single systematic misread (which may share a longer accidental suffix).
    return max(shared, key=lambda suffix: (counts[suffix], len(suffix)))


def run_ocr(image_bgr: np.ndarray) -> dict[str, Any] | None:
    """OCR a whole note image with multi-pass consensus across both engines."""
    if image_bgr is None or image_bgr.size == 0:
        return None
    rapid_available = get_ocr_engine() is not None
    easy_available = _get_easyocr_reader() is not None
    if not rapid_available and not easy_available:
        return None

    candidates = _apply_easyocr_policy(_rapidocr_passes(image_bgr), _easyocr_lines(image_bgr))
    lines = consensus_merge(candidates)
    full_text = "\n".join(line["text"] for line in lines)
    engines = sorted({str(line.get("engine", "")) for line in lines if line.get("engine")})
    label = "+".join(name if name != "easyocr" else "easyocr(bn,en)" for name in engines) or (
        "rapidocr" if rapid_available else "easyocr(bn,en)"
    )
    candidates = extract_serial_candidates(full_text)
    for line in lines:
        core = _shared_digit_suffix(line.get("variants") or [])
        if core and core not in candidates:
            candidates.append(core)
    return {
        "text": full_text,
        "lines": lines,
        "engine": label,
        "serial_candidates": candidates,
        "denominations": suggest_denominations(full_text),
    }
