"""Serial-number panel analysis.

Two independent checks are exposed:

* :func:`estimate_panel_characters` -- the reference approach. At several
  thresholds the panel is segmented and character-sized contours are counted.
  Exactly ``expected_chars`` surviving glyphs is weak evidence that a full serial
  number is present and legible.
* :func:`read_serial` -- real OCR via RapidOCR (bundled ONNX models, fully
  offline) followed by a profile-supplied format regex. OCR is optional: when the
  engine is unavailable the evidence is reported as ``UNAVAILABLE`` rather than
  guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class PanelResult:
    expected_chars: int
    best_char_count: int
    ok: bool
    conclusive: bool
    attempts: list[dict[str, Any]] = field(default_factory=list)
    annotated: np.ndarray | None = None

    @property
    def confidence(self) -> float:
        if not self.attempts:
            return 0.0
        passing = sum(1 for a in self.attempts if a["char_count"] == self.expected_chars)
        return float(min(1.0, passing / 3.0))


@dataclass(slots=True)
class OcrResult:
    text: str
    confidence: float | None
    format_ok: bool | None
    engine: str
    detail: dict[str, Any] = field(default_factory=dict)


def estimate_panel_characters(
    panel_gray: np.ndarray,
    panel_bgr: np.ndarray | None,
    *,
    expected_chars: int = 9,
    threshold_range: tuple[int, int, int] = (95, 155, 5),
    min_area: int = 150,
    min_height: int = 17,
    bottom_margin: int = 40,
) -> PanelResult:
    if panel_gray.size == 0:
        return PanelResult(expected_chars, 0, False, False)

    h_img, _ = panel_gray.shape[:2]
    attempts: list[dict[str, Any]] = []
    passing_crops: list[np.ndarray] = []
    best_count = 0

    for threshold_value in range(threshold_range[0], threshold_range[1], threshold_range[2]):
        _, binary = cv2.threshold(panel_gray, threshold_value, 255, cv2.THRESH_BINARY)
        masked = cv2.bitwise_and(panel_gray, panel_gray, mask=binary)
        contours, _ = cv2.findContours(masked, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

        rects: list[list[int]] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if x != 0:
                rects.append([x, y, w, h])
        rects.sort()

        rects = [r for r in rects if r[2] * r[3] > min_area]

        # Drop rectangles contained in a later, wider rectangle.
        i = 0
        while i < len(rects):
            x, _, w, _ = rects[i]
            j = i + 1
            while j < len(rects):
                x0, _, w0, _ = rects[j]
                if (x + w) >= x0 + w0:
                    rects.pop(j)
                else:
                    break
            i += 1

        # Drop rects that float too far above the bottom or are too short.
        i = 0
        while i < len(rects):
            _, y, _, h = rects[i]
            if (h_img - (y + h)) > bottom_margin or h < min_height:
                rects.pop(i)
            else:
                i += 1

        annotated = panel_bgr.copy() if panel_bgr is not None else None
        if annotated is not None:
            for x, y, w, h in rects:
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 1)

        char_count = len(rects)
        best_count = max(best_count, char_count)
        attempts.append(
            {
                "threshold": threshold_value,
                "char_count": char_count,
                "boxes": [list(r) for r in rects],
            }
        )
        if char_count == expected_chars:
            if annotated is not None:
                passing_crops.append(annotated)
            if len(passing_crops) >= 3:
                break

    ok = bool(passing_crops)
    annotated_best = (
        passing_crops[len(passing_crops) // 2]
        if passing_crops
        else (panel_bgr.copy() if panel_bgr is not None else None)
    )
    return PanelResult(
        expected_chars=expected_chars,
        best_char_count=best_count,
        ok=ok,
        conclusive=True,
        attempts=attempts,
        annotated=annotated_best,
    )


_OCR_ENGINE = None
_OCR_FAILED = False


def _make_engine():
    """RapidOCR engine, upgraded to PP-OCRv5 det/rec ONNX when vendored locally.

    The bundled PP-OCRv4 English model misses small denomination numerals on
    low-resolution note photos; the PP-OCRv5 detector (Apache-2.0, via the
    monkt/paddleocr-onnx conversion) reads them reliably in A/B fixture tests.
    Falls back to the package defaults when the vendored files are absent.
    """
    from rapidocr_onnxruntime import RapidOCR

    root = Path(__file__).resolve().parents[3] / "data" / "ocr-models" / "ppocrv5"
    det, rec, keys = root / "det.onnx", root / "en_rec.onnx", root / "en_dict.txt"
    if det.is_file() and rec.is_file() and keys.is_file():
        return RapidOCR(det_model_path=str(det), rec_model_path=str(rec), rec_keys_path=str(keys))
    return RapidOCR()


def get_ocr_engine():
    """Return the shared RapidOCR engine, or None when unavailable (offline bundles)."""
    global _OCR_ENGINE, _OCR_FAILED
    if _OCR_FAILED:
        return None
    if _OCR_ENGINE is None:
        try:  # pragma: no cover - depends on optional package
            _OCR_ENGINE = _make_engine()
        except Exception:  # pragma: no cover
            _OCR_FAILED = True
            return None
    return _OCR_ENGINE


def read_serial(
    panel_bgr: np.ndarray,
    *,
    pattern: str | None = None,
    min_confidence: float = 0.55,
) -> OcrResult | None:
    """Run offline OCR. Returns ``None`` when no OCR engine is available."""

    global _OCR_ENGINE, _OCR_FAILED
    if _OCR_FAILED:
        return None
    if _OCR_ENGINE is None:
        try:  # pragma: no cover - depends on optional package
            _OCR_ENGINE = _make_engine()
        except Exception:  # pragma: no cover
            _OCR_FAILED = True
            return None

    try:  # pragma: no cover - heavy optional dependency
        result, _ = _OCR_ENGINE(panel_bgr)
    except Exception:
        return None
    if not result:
        return OcrResult("", 0.0, False if pattern else None, "rapidocr", {"boxes": 0})

    # Prefer the lowest, widest line: serial numbers sit on the bottom edge.
    lines: list[tuple[str, float, float]] = []
    for box, text, score in result:
        ys = [p[1] for p in box]
        min_y, max_y = min(ys), max(ys)
        text = re.sub(r"\s+", "", str(text)).upper()
        lines.append((text, float(score), (min_y + max_y) / 2.0))
    text = "".join(line[0] for line in lines)
    confidence = min((line[1] for line in lines), default=0.0)
    format_ok = bool(re.fullmatch(pattern, text)) if pattern else None
    return OcrResult(
        text=text,
        confidence=confidence,
        format_ok=format_ok,
        engine="rapidocr",
        detail={"lines": [{"text": t, "score": s} for t, s, _ in lines]},
    )
