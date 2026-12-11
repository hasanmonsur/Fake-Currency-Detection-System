"""Intaglio bleed-line counting (the reference 'Feature 8 / Feature 9').

Bleed lines are short raised-ink strokes near the left/right margins. For each
image column we count white->black transitions after Otsu-free fixed
thresholding; columns with implausible counts are discarded as noise. The mean
over *valid* columns is the bleed-line density.

A density inside the profile's expected window is evidence of an intaglio-printed
margin. A density outside it is evidence of a deficit, but only if enough columns
were usable; otherwise the result is inconclusive rather than a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class BleedLineResult:
    density: float | None
    expected_min: float
    expected_max: float
    valid_columns: int
    total_columns: int
    ok: bool
    conclusive: bool
    binary: np.ndarray | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        if self.total_columns == 0:
            return 0.0
        usable = self.valid_columns / self.total_columns
        return float(min(1.0, usable * 1.5))


def count_bleed_lines(
    bgr_or_gray: np.ndarray,
    *,
    expected: tuple[float, float],
    threshold: int = 130,
    max_per_column: int = 10,
    min_valid_columns: int = 8,
) -> BleedLineResult:
    image = bgr_or_gray
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.size == 0:
        return BleedLineResult(
            None, expected[0], expected[1], 0, 0, False, False, detail={"error": "empty crop"}
        )

    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    dark = (binary < 128).astype(np.int8)

    # Column-wise white->black transitions.
    black_onset = np.clip(dark[1:, :] - dark[:-1, :], 0, 1)
    counts = black_onset.sum(axis=0)
    total_columns = int(counts.size)

    valid = counts[(counts > 0) & (counts < max_per_column)]
    valid_columns = int(valid.size)

    if valid_columns < min_valid_columns:
        # Not enough usable columns to make a claim about intaglio lines.
        density = float(valid.mean()) if valid_columns else None
        return BleedLineResult(
            density,
            expected[0],
            expected[1],
            valid_columns,
            total_columns,
            ok=False,
            conclusive=False,
            binary=binary,
            detail={
                "reason": "too few usable columns",
                "min_valid_columns": min_valid_columns,
                "counts_histogram": _histogram(counts),
            },
        )

    density = float(valid.mean())
    ok = expected[0] <= density <= expected[1]
    return BleedLineResult(
        density,
        expected[0],
        expected[1],
        valid_columns,
        total_columns,
        ok=ok,
        conclusive=True,
        binary=binary,
        detail={
            "column_count_std": float(valid.std()),
            "counts_histogram": _histogram(counts),
        },
    )


def _histogram(counts: np.ndarray) -> dict[str, int]:
    values, frequencies = np.unique(counts, return_counts=True)
    return {str(int(v)): int(f) for v, f in zip(values, frequencies, strict=True)}
