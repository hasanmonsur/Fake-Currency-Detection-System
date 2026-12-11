"""ORB feature matching + homography localisation of a reference sub-feature.

Ported from the reference implementation, with three hardening changes:

* matches are rejected when too few survive RANSAC;
* the homography is validated (finite, non-degenerate, plausible area);
* the located crop is returned together with its SSIM instead of plotting it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .ssim import ssim


@dataclass(slots=True)
class MatchResult:
    found: bool
    reason: str
    crop: np.ndarray | None = None
    score: float | None = None
    area: int = 0
    bbox: tuple[int, int, int, int] | None = None
    matches: int = 0
    inliers: int = 0
    homography: np.ndarray | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class OrbConfig:
    nfeatures: int = 700
    scale_factor: float = 1.2
    nlevels: int = 8
    edge_threshold: int = 15
    max_hamming_distance: int = 60
    min_good_matches: int = 12
    ransac_reproj_threshold: float = 5.0


class TemplateMatcher:
    def __init__(self, config: OrbConfig | None = None) -> None:
        self.config = config or OrbConfig()
        self._orb = cv2.ORB_create(
            self.config.nfeatures,
            self.config.scale_factor,
            self.config.nlevels,
            self.config.edge_threshold,
        )
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # ------------------------------------------------------------------
    def match(
        self,
        template_bgr: np.ndarray,
        query_bgr: np.ndarray,
        *,
        search_region: tuple[int, int, int, int] | None = None,
        area_limits: tuple[int, int] | None = None,
        display_mask: bool = True,
    ) -> MatchResult:
        """Locate ``template_bgr`` inside ``query_bgr`` and score the crop.

        ``search_region`` is ``(x0, x1, y0, y1)`` -- the same ordering used by the
        reference notebooks, kept for configurability of imported profiles.
        """

        template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        query_gray = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2GRAY)

        masked = query_gray
        if search_region is not None:
            x0, x1, y0, y1 = search_region
            masked = np.zeros_like(query_gray)
            x0, x1 = max(0, x0), min(query_gray.shape[1], x1)
            y0, y1 = max(0, y0), min(query_gray.shape[0], y1)
            masked[y0:y1, x0:x1] = query_gray[y0:y1, x0:x1]

        kpts1, descs1 = self._orb.detectAndCompute(template_gray, None)
        kpts2, descs2 = self._orb.detectAndCompute(masked, None)
        if descs1 is None or descs2 is None or len(kpts1) < 4 or len(kpts2) < 4:
            return MatchResult(False, "insufficient ORB keypoints", matches=0)

        matches = self._bf.match(descs1, descs2)
        matches = sorted(matches, key=lambda m: m.distance)
        good = [m for m in matches if m.distance <= self.config.max_hamming_distance]
        if len(good) < self.config.min_good_matches:
            return MatchResult(
                False,
                f"only {len(good)} acceptable ORB matches",
                matches=len(good),
            )

        src_pts = np.float32([kpts1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kpts2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, self.config.ransac_reproj_threshold
        )
        if homography is None or not np.all(np.isfinite(homography)):
            return MatchResult(False, "homography could not be estimated", matches=len(good))
        if abs(np.linalg.det(homography[:2, :2])) < 1e-6:
            return MatchResult(False, "degenerate homography", matches=len(good))

        h, w = template_bgr.shape[:2]
        corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(corners, homography)

        x, y, bw, bh = cv2.boundingRect(projected)
        area = int(bw * bh)
        inliers = int(mask.sum()) if mask is not None else 0

        if area_limits is not None:
            min_area, max_area = area_limits
            if not min_area <= area <= max_area:
                # Fallback: bounding rect of the inlier destination points, as in
                # the reference implementation.
                if inliers >= 4:
                    pts = dst_pts[mask.ravel() == 1]
                    x, y, bw, bh = cv2.boundingRect(pts)
                    area = int(bw * bh)
                if not min_area <= area <= max_area:
                    return MatchResult(
                        False,
                        f"located area {area}px outside permitted [{min_area}, {max_area}]",
                        area=area,
                        matches=len(good),
                        inliers=inliers,
                        homography=homography,
                    )

        x = max(0, x)
        y = max(0, y)
        bw = min(bw, query_bgr.shape[1] - x)
        bh = min(bh, query_bgr.shape[0] - y)
        if bw <= 8 or bh <= 8:
            return MatchResult(False, "located region too small to score", area=area)

        crop = query_bgr[y : y + bh, x : x + bw]
        template_resized = cv2.resize(template_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        score = ssim_on_pair(template_resized, crop)

        return MatchResult(
            True,
            "matched",
            crop=crop,
            score=score,
            area=area,
            bbox=(x, y, bw, bh),
            matches=len(good),
            inliers=inliers,
            homography=homography,
            detail={
                "detector": "ORB",
                "search_region": search_region,
                "display_mask": display_mask,
            },
        )


def ssim_on_pair(a: np.ndarray, b: np.ndarray) -> float:
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(
            gray_b, (gray_a.shape[1], gray_a.shape[0]), interpolation=cv2.INTER_AREA
        )
    return ssim(gray_a, gray_b)


def best_of(results: Sequence[MatchResult]) -> MatchResult | None:
    scored = [r for r in results if r.found and r.score is not None]
    if not scored:
        return None
    return max(scored, key=lambda r: r.score or 0.0)
