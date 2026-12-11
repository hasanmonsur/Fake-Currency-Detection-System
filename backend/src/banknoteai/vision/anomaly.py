"""PatchCore-style anomaly detection runtime (self-contained reference implementation).

Bundle format (single zip artifact, registered like any other model):

    backbone.onnx      feature extractor exporting patch features [1, C, H, W]
    memory_bank.npy    coreset of genuine patch embeddings, float32 [N, C]
    config.json        preprocessing + score-normalisation parameters

Scoring follows PatchCore's core idea with documented simplifications: image
score is the maximum nearest-neighbour distance from any image patch to the
genuine memory bank (no neighbour-density reweighting), squashed through the
calibration mean/std fitted on held-out genuine captures. The squashed value is
an *uncalibrated* anomaly indicator for evidence display; the pipeline keeps
anomaly evidence INCONCLUSIVE until a profile's operating point is validated
on real captures (see MODEL_TRAINING_PLAN.md).
"""

from __future__ import annotations

import json
import math
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

REQUIRED_BUNDLE_FILES = ("backbone.onnx", "memory_bank.npy", "config.json")


class BundleError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PatchCoreBundle:
    backbone_path: Path
    memory_bank: np.ndarray
    config: dict[str, Any]
    workdir: Path


def _safe_member(name: str) -> bool:
    return (
        bool(name)
        and "/" not in name
        and "\\" not in name
        and name not in (".", "..")
        and not Path(name).is_absolute()
    )


def load_patchcore_bundle(bundle_path: Path) -> PatchCoreBundle:
    """Load and validate a PatchCore zip bundle. Rejects traversal/missing/corrupt members."""
    if not zipfile.is_zipfile(bundle_path):
        raise BundleError("patchcore bundle must be a zip archive")
    workdir = Path(tempfile.mkdtemp(prefix="banknoteai-patchcore-"))
    with zipfile.ZipFile(bundle_path) as archive:
        names = archive.namelist()
        for required in REQUIRED_BUNDLE_FILES:
            if required not in names:
                raise BundleError(f"patchcore bundle is missing {required}")
        for name in names:
            if not _safe_member(name):
                raise BundleError(f"unsafe bundle member name: {name!r}")
        archive.extractall(workdir)  # names validated above; no subdirectories allowed

    config_path = workdir / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleError(f"patchcore config is not valid JSON: {exc}") from exc

    try:
        memory_bank = np.load(workdir / "memory_bank.npy", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise BundleError(f"patchcore memory bank cannot be loaded: {exc}") from exc
    if memory_bank.ndim != 2 or memory_bank.size == 0:
        raise BundleError("memory bank must be a non-empty [N, C] array")
    if not np.all(np.isfinite(memory_bank)):
        raise BundleError("memory bank contains non-finite values")
    return PatchCoreBundle(
        backbone_path=workdir / "backbone.onnx",
        memory_bank=np.ascontiguousarray(memory_bank, dtype=np.float32),
        config=config,
        workdir=workdir,
    )


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def patch_nn_distances(patches: np.ndarray, bank: np.ndarray, *, chunk: int = 1024) -> np.ndarray:
    """Minimum Euclidean distance from each patch to the memory bank."""
    if patches.ndim != 2 or bank.ndim != 2 or patches.shape[1] != bank.shape[1]:
        raise ValueError("patches and bank must be [N, C] with matching C")
    bank_sq = np.sum(bank.astype(np.float64) ** 2, axis=1)
    minima = np.empty(patches.shape[0], dtype=np.float64)
    for start in range(0, patches.shape[0], chunk):
        block = patches[start : start + chunk].astype(np.float64)
        dist_sq = np.sum(block**2, axis=1)[:, None] + bank_sq[None, :] - 2.0 * (block @ bank.T)
        minima[start : start + chunk] = np.sqrt(np.maximum(dist_sq.min(axis=1), 0.0))
    return minima


def image_anomaly_scores(
    patches: np.ndarray,
    bank: np.ndarray,
    *,
    norm_mean: float,
    norm_std: float,
) -> tuple[float, float]:
    """Return (raw max patch distance, squashed calibrated score in [0, 1])."""
    distances = patch_nn_distances(normalize_rows(patches), normalize_rows(bank))
    raw = float(distances.max()) if distances.size else 0.0
    std = norm_std if norm_std and math.isfinite(norm_std) and norm_std > 0 else 1.0
    z = (raw - norm_mean) / std
    squashed = 1.0 / (1.0 + math.exp(-max(min(z, 60.0), -60.0)))
    return raw, float(squashed)


class PatchCoreRuntime:
    """ONNX backbone + memory-bank anomaly scorer. Matches the pipeline's runtime protocol."""

    def __init__(
        self,
        bundle_path: Path | str,
        manifest: dict[str, Any],
        *,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.name = f"{manifest.get('name', 'patchcore')}@{manifest.get('version', '?')}"
        self.manifest = manifest
        runtime = manifest.get("runtime", {})
        if runtime.get("model_type") != "patchcore":
            raise BundleError("manifest runtime.model_type must be 'patchcore'")
        self.bundle = load_patchcore_bundle(Path(bundle_path))
        config = self.bundle.config
        self.width, self.height = (
            int(v) for v in config.get("size", runtime.get("size", [224, 224]))
        )
        self.resize_mode = config.get("resize_mode", runtime.get("resize_mode", "letterbox"))
        if self.resize_mode not in ("stretch", "letterbox"):
            raise BundleError("unsupported resize mode")
        self.mean = np.asarray(config.get("mean", runtime.get("mean", [0, 0, 0])), dtype=np.float32)
        self.std = np.asarray(config.get("std", runtime.get("std", [1, 1, 1])), dtype=np.float32)
        if self.mean.shape != (3,) or self.std.shape != (3,) or not np.all(self.std > 0):
            raise BundleError("normalization must specify three positive standard deviations")
        self.norm_mean = float(config.get("norm_mean", runtime.get("norm_mean", 0.0)))
        self.norm_std = float(config.get("norm_std", runtime.get("norm_std", 1.0)))
        self.input_name = config.get("input_name", "image")
        self.output_name = config.get("output_name", runtime.get("output_name", "features"))

        if session_factory is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session_factory = lambda path: ort.InferenceSession(  # noqa: E731
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        self.session = session_factory(self.bundle.backbone_path)
        self.bank = normalize_rows(self.bundle.memory_bank)
        if self.bank.shape[1] == 0:
            raise BundleError("memory bank has no features")

    # ------------------------------------------------------------------
    def _tensor(self, image_bgr: np.ndarray) -> np.ndarray:
        if (
            image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or not image_bgr.size
        ):
            raise ValueError("patchcore requires a nonempty uint8 BGR image")
        if self.resize_mode == "letterbox":
            h, w = image_bgr.shape[:2]
            scale = min(self.width / w, self.height / h)
            rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
            resized = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
            x, y = (self.width - rw) // 2, (self.height - rh) // 2
            resized[y : y + rh, x : x + rw] = cv2.resize(image_bgr, (rw, rh))
        else:
            resized = cv2.resize(image_bgr, (self.width, self.height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])

    def _patches(self, image_bgr: np.ndarray) -> np.ndarray:
        tensor = self._tensor(image_bgr)
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        features = np.asarray(outputs[0], dtype=np.float32)
        if features.ndim != 4 or features.shape[0] != 1:
            raise ValueError("backbone must return [1, C, H, W] patch features")
        channels, height, width = features.shape[1], features.shape[2], features.shape[3]
        if channels != self.bank.shape[1]:
            raise ValueError(
                f"backbone channels {channels} do not match memory bank width {self.bank.shape[1]}"
            )
        return features[0].reshape(channels, height * width).T

    def raw_score(self, image_bgr: np.ndarray) -> float:
        distances = patch_nn_distances(normalize_rows(self._patches(image_bgr)), self.bank)
        return float(distances.max()) if distances.size else 0.0

    def score(self, image_bgr: np.ndarray) -> float:
        """Squashed anomaly score in [0, 1]; higher means more abnormal."""
        _, squashed = image_anomaly_scores(
            self._patches(image_bgr),
            self.bank,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        return squashed


# ---------------------------------------------------------------------------
# PaDiM: per-position multivariate Gaussian over randomly projected patches.
# Bundle zip: backbone.onnx + padim_stats.npz (mean, precision, projection)
# + config.json. Same safety posture as PatchCore: evidence only, INCONCLUSIVE
# until an operating point is validated on authorized captures.
# ---------------------------------------------------------------------------

PADIM_REQUIRED_FILES = ("backbone.onnx", "padim_stats.npz", "config.json")


@dataclass(frozen=True, slots=True)
class PaDiMBundle:
    backbone_path: Path
    mean: np.ndarray
    precision: np.ndarray
    projection: np.ndarray
    config: dict[str, Any]
    workdir: Path


def load_padim_bundle(bundle_path: Path) -> PaDiMBundle:
    if not zipfile.is_zipfile(bundle_path):
        raise BundleError("padim bundle must be a zip archive")
    workdir = Path(tempfile.mkdtemp(prefix="banknoteai-padim-"))
    with zipfile.ZipFile(bundle_path) as archive:
        names = archive.namelist()
        for required in PADIM_REQUIRED_FILES:
            if required not in names:
                raise BundleError(f"padim bundle is missing {required}")
        for name in names:
            if not _safe_member(name):
                raise BundleError(f"unsafe bundle member name: {name!r}")
        archive.extractall(workdir)

    try:
        config = json.loads((workdir / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleError(f"padim config is not valid JSON: {exc}") from exc
    try:
        with np.load(workdir / "padim_stats.npz", allow_pickle=False) as stats:
            mean = np.asarray(stats["mean"], dtype=np.float64)
            precision = np.asarray(stats["precision"], dtype=np.float64)
            projection = np.asarray(stats["projection"], dtype=np.float64)
    except (OSError, ValueError, KeyError) as exc:
        raise BundleError(f"padim stats cannot be loaded: {exc}") from exc
    if mean.ndim != 2 or precision.ndim != 3 or projection.ndim != 2:
        raise BundleError("padim stats must be mean [P,D], precision [P,D,D], projection [C,D]")
    positions, dims = mean.shape
    if precision.shape != (positions, dims, dims) or projection.shape[1] != dims:
        raise BundleError("padim stats shapes are inconsistent")
    if not (
        np.all(np.isfinite(mean))
        and np.all(np.isfinite(precision))
        and np.all(np.isfinite(projection))
    ):
        raise BundleError("padim stats contain non-finite values")
    return PaDiMBundle(
        backbone_path=workdir / "backbone.onnx",
        mean=mean,
        precision=precision,
        projection=projection,
        config=config,
        workdir=workdir,
    )


def mahalanobis_distances(
    projected_patches: np.ndarray, mean: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """Per-position Mahalanobis distance for patches already projected to [P, D]."""
    if projected_patches.ndim != 2 or projected_patches.shape != mean.shape:
        raise ValueError("projected patches must match mean shape [P, D]")
    diff = projected_patches - mean
    dist_sq = np.einsum("pd,pde,pe->p", diff, precision, diff)
    return np.sqrt(np.maximum(dist_sq, 0.0))


def padim_image_scores(
    patches: np.ndarray,
    projection: np.ndarray,
    mean: np.ndarray,
    precision: np.ndarray,
    *,
    norm_mean: float,
    norm_std: float,
) -> tuple[float, float]:
    """Return (raw max Mahalanobis distance, squashed score in [0, 1])."""
    if patches.ndim != 2 or patches.shape[1] != projection.shape[0]:
        raise ValueError("patches must be [P, C] matching the projection input width")
    projected = patches @ projection
    distances = mahalanobis_distances(projected, mean, precision)
    raw = float(distances.max()) if distances.size else 0.0
    std = norm_std if norm_std and math.isfinite(norm_std) and norm_std > 0 else 1.0
    z = (raw - norm_mean) / std
    squashed = 1.0 / (1.0 + math.exp(-max(min(z, 60.0), -60.0)))
    return raw, float(squashed)


class PaDiMRuntime:
    """ONNX backbone + per-position Gaussian anomaly scorer (pipeline runtime protocol)."""

    def __init__(
        self,
        bundle_path: Path | str,
        manifest: dict[str, Any],
        *,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.name = f"{manifest.get('name', 'padim')}@{manifest.get('version', '?')}"
        self.manifest = manifest
        runtime = manifest.get("runtime", {})
        if runtime.get("model_type") != "padim":
            raise BundleError("manifest runtime.model_type must be 'padim'")
        self.bundle = load_padim_bundle(Path(bundle_path))
        config = self.bundle.config
        self.width, self.height = (
            int(v) for v in config.get("size", runtime.get("size", [224, 224]))
        )
        self.resize_mode = config.get("resize_mode", runtime.get("resize_mode", "letterbox"))
        if self.resize_mode not in ("stretch", "letterbox"):
            raise BundleError("unsupported resize mode")
        self.mean_norm = np.asarray(
            config.get("mean", runtime.get("mean", [0, 0, 0])), dtype=np.float32
        )
        self.std_norm = np.asarray(
            config.get("std", runtime.get("std", [1, 1, 1])), dtype=np.float32
        )
        if (
            self.mean_norm.shape != (3,)
            or self.std_norm.shape != (3,)
            or not np.all(self.std_norm > 0)
        ):
            raise BundleError("normalization must specify three positive standard deviations")
        self.norm_mean = float(config.get("norm_mean", runtime.get("norm_mean", 0.0)))
        self.norm_std = float(config.get("norm_std", runtime.get("norm_std", 1.0)))
        self.input_name = config.get("input_name", "image")
        self.output_name = config.get("output_name", runtime.get("output_name", "features"))

        if session_factory is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session_factory = lambda path: ort.InferenceSession(  # noqa: E731
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        self.session = session_factory(self.bundle.backbone_path)

    def _tensor(self, image_bgr: np.ndarray) -> np.ndarray:
        if (
            image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or not image_bgr.size
        ):
            raise ValueError("padim requires a nonempty uint8 BGR image")
        if self.resize_mode == "letterbox":
            h, w = image_bgr.shape[:2]
            scale = min(self.width / w, self.height / h)
            rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
            resized = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
            x, y = (self.width - rw) // 2, (self.height - rh) // 2
            resized[y : y + rh, x : x + rw] = cv2.resize(image_bgr, (rw, rh))
        else:
            resized = cv2.resize(image_bgr, (self.width, self.height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) / 255.0 - self.mean_norm) / self.std_norm
        return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])

    def _patches(self, image_bgr: np.ndarray) -> np.ndarray:
        tensor = self._tensor(image_bgr)
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        features = np.asarray(outputs[0], dtype=np.float64)
        if features.ndim != 4 or features.shape[0] != 1:
            raise ValueError("backbone must return [1, C, H, W] patch features")
        channels, height, width = features.shape[1], features.shape[2], features.shape[3]
        patches = features[0].reshape(channels, height * width).T
        expected_positions = self.bundle.mean.shape[0]
        if patches.shape[0] != expected_positions:
            raise ValueError(
                f"backbone produced {patches.shape[0]} positions but the model expects "
                f"{expected_positions}"
            )
        return patches

    def raw_score(self, image_bgr: np.ndarray) -> float:
        raw, _ = padim_image_scores(
            self._patches(image_bgr),
            self.bundle.projection,
            self.bundle.mean,
            self.bundle.precision,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        return raw

    def score(self, image_bgr: np.ndarray) -> float:
        _, squashed = padim_image_scores(
            self._patches(image_bgr),
            self.bundle.projection,
            self.bundle.mean,
            self.bundle.precision,
            norm_mean=self.norm_mean,
            norm_std=self.norm_std,
        )
        return squashed
