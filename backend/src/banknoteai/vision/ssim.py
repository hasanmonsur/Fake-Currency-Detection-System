"""Structural similarity (SSIM) without a scikit-image dependency.

Implements the standard Wang et al. formulation with a Gaussian window, matching
the semantics of ``skimage.metrics.structural_similarity`` for 8-bit grayscale
images (``data_range=255``). Keeping it in-house makes inference deterministic
and removes a heavy dependency from the edge runtime.
"""

from __future__ import annotations

import cv2
import numpy as np

_C1 = (0.01 * 255.0) ** 2
_C2 = (0.03 * 255.0) ** 2


def _gaussian_window(win_size: int, sigma: float) -> np.ndarray:
    if win_size % 2 == 0:
        raise ValueError("win_size must be odd")
    coords = np.arange(win_size, dtype=np.float64) - (win_size - 1) / 2.0
    g = np.exp(-(coords**2) / (2.0 * sigma**2))
    g /= g.sum()
    return np.outer(g, g)


def _filter(image: np.ndarray, window: np.ndarray) -> np.ndarray:
    return cv2.filter2D(image, -1, window, borderType=cv2.BORDER_REFLECT)


def ssim(
    image_a: np.ndarray,
    image_b: np.ndarray,
    *,
    win_size: int = 7,
    sigma: float = 1.5,
    data_range: float = 255.0,
) -> float:
    """Return the mean SSIM of two same-sized grayscale images in ``[-1, 1]``."""

    if image_a.shape != image_b.shape:
        raise ValueError(f"shape mismatch: {image_a.shape} vs {image_b.shape}")
    a = image_a.astype(np.float64)
    b = image_b.astype(np.float64)
    if data_range != 255.0:
        scale = 255.0 / data_range
        a = a * scale
        b = b * scale

    window = _gaussian_window(win_size, sigma)
    npix = float(win_size * win_size)
    cov_norm = npix / (npix - 1.0)

    ux = _filter(a, window)
    uy = _filter(b, window)
    uxx = _filter(a * a, window)
    uyy = _filter(b * b, window)
    uxy = _filter(a * b, window)

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    numerator = (2.0 * ux * uy + _C1) * (2.0 * vxy + _C2)
    denominator = (ux * ux + uy * uy + _C1) * (vx + vy + _C2)
    ssim_map = numerator / denominator

    pad = (win_size - 1) // 2
    if ssim_map.shape[0] > 2 * pad and ssim_map.shape[1] > 2 * pad:
        ssim_map = ssim_map[pad:-pad, pad:-pad]
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


def ssim_on_same_shape(
    image_a: np.ndarray, image_b: np.ndarray, *, win_size: int = 7, sigma: float = 1.5
) -> float:
    """Resize ``image_b`` to ``image_a``'s shape and compare grayscale means."""
    a = to_gray(image_a)
    b = to_gray(image_b)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return ssim(a, b, win_size=win_size, sigma=sigma)


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
