"""Build a PaDiM-style anomaly bundle from genuine captures only.

Usage: python -m banknoteai.ml.train_padim manifest.json dataset-root output-dir --profile KEY
Install the optional ml dependencies in an isolated environment first.

Per feature-map position, genuine patch embeddings (randomly projected to a
lower dimension) are modelled with a multivariate Gaussian; an image score is
the maximum Mahalanobis distance over positions, normalised by held-out
genuine calibration scores. Counterfeit samples, when present, are scored for
the report only. Research bundle only — not a validated anomaly detector.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from ..vision.anomaly import mahalanobis_distances
from .dataset import DatasetManifest, _file_path
from .train_anomaly import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _load_backbone_weights,
    _select,
    make_feature_extractor,
)
from .train_screening import image_tensor


def extract_position_patches(extractor, rows, root: Path) -> np.ndarray:
    """Return float32 patches shaped [images, positions, channels] (row-normalised)."""
    import torch

    extractor.eval()
    per_image: list[np.ndarray] = []
    with torch.inference_mode():
        for row in rows:
            tensor = image_tensor(_file_path(root, row.file_path), IMAGE_SIZE)[None]
            features = extractor(tensor)[0].numpy()  # [C, H, W]
            patches = features.reshape(features.shape[0], -1).T.astype(np.float64)
            norms = np.linalg.norm(patches, axis=1, keepdims=True)
            per_image.append(patches / np.maximum(norms, 1e-12))
    if not per_image:
        raise ValueError("no images supplied for feature extraction")
    return np.stack(per_image)


def fit_gaussians(
    projected: np.ndarray, *, regularization: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    """projected: [N, P, D] -> per-position mean [P,D] and precision [P,D,D]."""
    if projected.ndim != 3 or projected.shape[0] < 2:
        raise ValueError("need at least two images to fit per-position Gaussians")
    count, positions, dims = projected.shape
    mean = projected.mean(axis=0)
    precision = np.empty((positions, dims, dims), dtype=np.float64)
    eye = np.eye(dims, dtype=np.float64) * regularization
    for pos in range(positions):
        centered = projected[:, pos, :] - mean[pos]
        covariance = (centered.T @ centered) / max(count - 1, 1) + eye
        precision[pos] = np.linalg.inv(covariance)
    return mean, precision


def image_raw_scores(
    projected_images: np.ndarray, mean: np.ndarray, precision: np.ndarray
) -> list[float]:
    scores = []
    for patches in projected_images:
        distances = mahalanobis_distances(patches, mean, precision)
        scores.append(float(distances.max()) if distances.size else 0.0)
    return scores


def build(args) -> dict:
    import torch

    if args.feature_dim < 2 or args.seed < 0 or args.threads < 1:
        raise ValueError("require feature_dim >= 2, seed >= 0 and positive threads")
    raw = args.manifest.read_bytes()
    manifest = DatasetManifest.model_validate_json(raw)
    partitions = _select(manifest, args.root, args.profile)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(
            "output directory must be empty; existing experiments are never overwritten"
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    extractor = make_feature_extractor(args.architecture)
    if args.initial_weights:
        _load_backbone_weights(extractor, args.architecture, args.initial_weights)
    extractor.eval()

    train_patches = extract_position_patches(extractor, partitions["train_genuine"], args.root)
    _images, positions, channels = train_patches.shape
    rng = np.random.default_rng(args.seed)
    projection = (
        rng.standard_normal((channels, args.feature_dim)) / np.sqrt(args.feature_dim)
    ).astype(np.float64)

    train_projected = train_patches @ projection
    mean, precision = fit_gaussians(train_projected, regularization=args.regularization)

    calibration_patches = extract_position_patches(
        extractor, partitions["calibration_genuine"], args.root
    )
    calibration_scores = image_raw_scores(calibration_patches @ projection, mean, precision)
    norm_mean = float(np.mean(calibration_scores))
    norm_std = float(np.std(calibration_scores)) or 1.0

    counterfeit_scores: list[float] = []
    if partitions["counterfeit"]:
        counterfeit_patches = extract_position_patches(
            extractor, partitions["counterfeit"], args.root
        )
        counterfeit_scores = image_raw_scores(counterfeit_patches @ projection, mean, precision)

    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / "backbone.onnx"
    torch.onnx.export(
        extractor,
        torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE),
        str(onnx_path),
        input_names=["image"],
        output_names=["features"],
        opset_version=17,
        dynamo=False,
    )

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    parity_error = 0.0
    with torch.inference_mode():
        for row in partitions["calibration_genuine"][:2]:
            tensor = image_tensor(_file_path(args.root, row.file_path), IMAGE_SIZE)
            expected = extractor(tensor[None])[0].numpy()
            actual = session.run(["features"], {"image": tensor.numpy()[None]})[0][0]
            parity_error = max(parity_error, float(np.max(np.abs(expected - actual))))
    if parity_error > 5e-4:
        raise ValueError(f"ONNX parity failed: {parity_error}")

    config = {
        "architecture": args.architecture,
        "size": [IMAGE_SIZE, IMAGE_SIZE],
        "resize_mode": "letterbox",
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "input_name": "image",
        "output_name": "features",
        "feature_dim": int(args.feature_dim),
        "positions": int(positions),
        "regularization": float(args.regularization),
    }
    stats_buffer = io.BytesIO()
    np.savez_compressed(
        stats_buffer,
        mean=mean.astype(np.float32),
        precision=precision.astype(np.float32),
        projection=projection.astype(np.float32),
    )
    bundle_path = args.output / "padim_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(onnx_path, "backbone.onnx")
        archive.writestr("padim_stats.npz", stats_buffer.getvalue())
        archive.writestr("config.json", json.dumps(config, indent=2))

    artifact_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    export_manifest = {
        "name": f"{args.architecture}-padim-research",
        "version": "1",
        "kind": "anomaly",
        "training_status": "EXPERIMENTAL",
        "commercial_release_approved": False,
        "artifact_sha256": artifact_sha,
        "dataset_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "profile_key": args.profile,
        "runtime": {
            "model_type": "padim",
            "size": [IMAGE_SIZE, IMAGE_SIZE],
            "resize_mode": "letterbox",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "output_name": "features",
            "backbone": "backbone.onnx",
            "stats": "padim_stats.npz",
        },
    }
    report = {
        "status": "EXPERIMENTAL",
        "architecture": args.architecture,
        "seed": args.seed,
        "initial_weights_sha256": hashlib.sha256(args.initial_weights.read_bytes()).hexdigest()
        if args.initial_weights
        else None,
        "genuine_train_images": int(train_patches.shape[0]),
        "genuine_calibration_images": int(calibration_patches.shape[0]),
        "positions": int(positions),
        "backbone_channels": int(channels),
        "feature_dim": int(args.feature_dim),
        "calibration_raw_scores": calibration_scores,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "counterfeit_raw_scores_report_only": counterfeit_scores,
        "onnx_max_feature_error": parity_error,
        "manifest": export_manifest,
        "commercial_release_approved": False,
        "limitations": [
            "Backbone weights are only as good as their provenance; random init is smoke-only",
            "Gaussian fit on few images per position is statistically fragile; production needs many genuine notes",
            "Metadata checks do not prove specimen authenticity or independence",
            "Anomaly score is supporting evidence; no validated operating point or commercial PASS",
        ],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(export_manifest, indent=2), encoding="utf-8"
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument(
        "--architecture", choices=["mobilenet_v3_large", "resnet18"], default="mobilenet_v3_large"
    )
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--regularization", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = build(args)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "feature_dim": report["feature_dim"],
                "commercial_release_approved": False,
            }
        )
    )


if __name__ == "__main__":
    main()
