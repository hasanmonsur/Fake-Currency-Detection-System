"""Image acquisition preprocessing and quality gating.

The canonical frame and filtering steps mirror the validated reference pipeline
(resize -> Gaussian blur -> grayscale) but the quality gate is an addition: a
capture that is blurred, glare-blown or too small must never reach the verifiers,
because a failed verification on unusable pixels is not evidence of a counterfeit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

MIN_WIDTH = 900
MIN_HEIGHT = 400
MIN_LAPLACIAN_VARIANCE = 55.0  # focus / sharpness
MIN_CONTRAST = 18.0  # std-dev of luminance
MIN_BRIGHTNESS = 35.0  # mean luminance
MAX_BRIGHTNESS = 225.0
MAX_GLARE_FRACTION = 0.06  # share of pixels at/above 250
MAX_TILT_DEGREES = 12.0  # document edge tilt, if detectable


class ImageDecodeError(ValueError):
    pass


@dataclass(slots=True)
class QualityReport:
    ok: bool
    score: float
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "score": round(self.score, 4),
            "reasons": list(self.reasons),
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


@dataclass(slots=True)
class PreprocessedImage:
    bgr: np.ndarray
    blurred: np.ndarray
    gray: np.ndarray
    original_size: tuple[int, int]
    canonical_size: tuple[int, int]
    quality: QualityReport
    localized: bool = False
    localization_fraction: float = 0.0


class ImagePreprocessor:
    def __init__(
        self,
        canonical_size: tuple[int, int] = (1167, 519),
        *,
        blur_ksize: int = 5,
        quality_thresholds: Mapping[str, float] | None = None,
        localize: bool = True,
        white_balance: bool = True,
    ) -> None:
        self.canonical_size = canonical_size
        self.blur_ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        self.localize = localize
        self.white_balance_enabled = white_balance
        self.thresholds = {
            "min_width": MIN_WIDTH,
            "min_height": MIN_HEIGHT,
            "min_laplacian_variance": MIN_LAPLACIAN_VARIANCE,
            "min_contrast": MIN_CONTRAST,
            "min_brightness": MIN_BRIGHTNESS,
            "max_brightness": MAX_BRIGHTNESS,
            "max_glare_fraction": MAX_GLARE_FRACTION,
            **(quality_thresholds or {}),
        }

    # ------------------------------------------------------------------
    def decode(self, data: bytes) -> np.ndarray:
        if not data:
            raise ImageDecodeError("empty image payload")
        buffer = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ImageDecodeError("unsupported or corrupt image")
        return image

    def assess_quality(self, image: np.ndarray) -> QualityReport:
        if image is None or image.size == 0:
            return QualityReport(False, 0.0, ["empty image"], {})
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())
        brightness = float(gray.mean())
        glare_fraction = float(np.count_nonzero(gray >= 250) / gray.size)

        # Normalised sub-scores (0..1).
        sharpness_score = min(
            laplacian_variance / (self.thresholds["min_laplacian_variance"] * 2), 1.0
        )
        contrast_score = min(contrast / (self.thresholds["min_contrast"] * 2), 1.0)
        exposure_score = 1.0 - min(abs(brightness - 130.0) / 130.0, 1.0)
        glare_score = 1.0 - min(
            glare_fraction / max(self.thresholds["max_glare_fraction"], 1e-6), 1.0
        )
        resolution_score = min(
            min(w / self.thresholds["min_width"], h / self.thresholds["min_height"]), 1.0
        )

        metrics = {
            "width": float(w),
            "height": float(h),
            "laplacian_variance": laplacian_variance,
            "contrast": contrast,
            "brightness": brightness,
            "glare_fraction": glare_fraction,
        }
        reasons: list[str] = []
        if w < self.thresholds["min_width"] or h < self.thresholds["min_height"]:
            reasons.append(
                f"resolution {w}x{h} below minimum "
                f"{int(self.thresholds['min_width'])}x{int(self.thresholds['min_height'])}"
            )
        if laplacian_variance < self.thresholds["min_laplacian_variance"]:
            reasons.append(f"image is blurred (focus variance {laplacian_variance:.1f})")
        if contrast < self.thresholds["min_contrast"]:
            reasons.append(f"contrast too low ({contrast:.1f})")
        if not self.thresholds["min_brightness"] <= brightness <= self.thresholds["max_brightness"]:
            reasons.append(f"exposure out of range (mean luminance {brightness:.1f})")
        if glare_fraction > self.thresholds["max_glare_fraction"]:
            reasons.append(f"specular glare covers {glare_fraction:.1%} of the frame")

        score = float(
            np.mean(
                [sharpness_score, contrast_score, exposure_score, glare_score, resolution_score]
            )
        )
        return QualityReport(ok=not reasons, score=score, reasons=reasons, metrics=metrics)

    # ------------------------------------------------------------------
    def _localize_note(self, image: np.ndarray) -> tuple[np.ndarray, bool, float]:
        """Crop to the note's quadrilateral boundary, removing surrounding background.

        Finds the largest plausible 4-point contour (≥25% of frame area) and
        perspective-warps it to a rectangle (deskews in the process). Falls
        back to the original image when no convincing quad exists — callers
        must never depend on localization succeeding.
        """
        height, width = image.shape[:2]
        frame_area = float(height * width)
        if frame_area == 0:
            return image, False, 0.0
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_quad = None
        best_fraction = 0.0
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            area = float(cv2.contourArea(contour))
            fraction = area / frame_area
            if fraction < 0.25:
                continue
            perimeter = cv2.arcLength(contour, True)
            quad = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(quad) != 4:
                continue
            if fraction > best_fraction:
                best_fraction = fraction
                best_quad = quad.reshape(4, 2).astype(np.float32)
        if best_quad is None:
            return image, False, 0.0

        points = best_quad
        sums = points.sum(axis=1)
        diffs = np.diff(points, axis=1).ravel()
        ordered = np.array(
            [
                points[np.argmin(sums)],
                points[np.argmin(diffs)],
                points[np.argmax(sums)],
                points[np.argmax(diffs)],
            ],
            dtype=np.float32,
        )
        (tl, tr, br, bl) = ordered
        warp_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        warp_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if warp_w < 50 or warp_h < 50:
            return image, False, best_fraction
        destination = np.array(
            [[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(ordered, destination)
        warped = cv2.warpPerspective(image, matrix, (warp_w, warp_h))
        return warped, True, best_fraction

    @staticmethod
    def _white_balance(bgr: np.ndarray) -> np.ndarray:
        """Gray-world white balance with clamped gains (mild, preserves print structure)."""
        means = bgr.reshape(-1, 3).mean(axis=0)
        gray_mean = float(means.mean())
        if gray_mean <= 0:
            return bgr
        scale = np.clip(gray_mean / np.maximum(means, 1e-6), 0.5, 2.0).astype(np.float32)
        return np.clip(bgr.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    def process(
        self, image: np.ndarray, *, canonical_size: tuple[int, int] | None = None
    ) -> PreprocessedImage:
        if image is None or image.size == 0:
            raise ImageDecodeError("empty image")
        target = canonical_size or self.canonical_size
        original_size = (image.shape[1], image.shape[0])

        localized_image = image
        found, fraction = False, 0.0
        if self.localize:
            localized_image, found, fraction = self._localize_note(image)

        resized = cv2.resize(localized_image, target, interpolation=cv2.INTER_AREA)
        balanced = self._white_balance(resized) if self.white_balance_enabled else resized
        blurred = cv2.GaussianBlur(balanced, (self.blur_ksize, self.blur_ksize), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        quality = self.assess_quality(image)
        quality.metrics["localized"] = 1.0 if found else 0.0
        quality.metrics["localization_fraction"] = round(float(fraction), 4)
        return PreprocessedImage(
            bgr=balanced,
            blurred=blurred,
            gray=gray,
            original_size=original_size,
            canonical_size=target,
            quality=quality,
            localized=found,
            localization_fraction=float(fraction),
        )
