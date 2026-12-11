"""PaDiM bundle/runtime contracts and Gaussian fitting math."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from banknoteai.vision.anomaly import (
    BundleError,
    PaDiMRuntime,
    load_padim_bundle,
    mahalanobis_distances,
    padim_image_scores,
)


def _write_bundle(tmp_path: Path, *, stats: dict | None = None, config: dict | None = None) -> Path:
    stats = stats or {
        "mean": np.zeros((1, 2), dtype=np.float32),
        "precision": np.eye(2, dtype=np.float32)[None, :, :],
        "projection": np.eye(2, dtype=np.float32),
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **stats)
    payload = {
        "backbone.onnx": b"not-a-real-onnx-file",
        "padim_stats.npz": buffer.getvalue(),
        "config.json": json.dumps(
            config
            or {
                "size": [8, 8],
                "resize_mode": "stretch",
                "mean": [0, 0, 0],
                "std": [1, 1, 1],
                "norm_mean": 2.0,
                "norm_std": 1.0,
                "input_name": "image",
                "output_name": "features",
            }
        ).encode(),
    }
    bundle = tmp_path / "padim.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
    return bundle


def test_mahalanobis_hand_computed():
    mean = np.zeros((1, 2))
    precision = np.eye(2)[None, :, :]
    distances = mahalanobis_distances(np.array([[3.0, 4.0]]), mean, precision)
    assert distances[0] == pytest.approx(5.0)
    raw, squashed = padim_image_scores(
        np.array([[3.0, 4.0]]), np.eye(2), mean, precision, norm_mean=2.0, norm_std=1.0
    )
    assert raw == pytest.approx(5.0)
    assert squashed == pytest.approx(1 / (1 + np.exp(-3.0)))


def test_fit_gaussians_tight_cluster_scores_near_zero():
    from banknoteai.ml.train_padim import fit_gaussians, image_raw_scores

    rng = np.random.default_rng(0)
    train = rng.normal(0, 0.01, (12, 3, 4)).astype(np.float64)
    train[:, :, 0] += np.arange(3)  # distinct per-position means
    mean, precision = fit_gaussians(train, regularization=0.01)
    scores = image_raw_scores(train[:2], mean, precision)
    assert max(scores) < 1.0
    far = train[:1].copy()
    far[0, 0, 0] += 5.0
    assert image_raw_scores(far, mean, precision)[0] > 10 * max(scores)


def test_padim_bundle_validation(tmp_path):
    bundle = load_padim_bundle(_write_bundle(tmp_path))
    assert bundle.mean.shape == (1, 2)
    assert bundle.projection.shape == (2, 2)

    bad = _write_bundle(
        tmp_path,
        stats={
            "mean": np.zeros((1, 2), dtype=np.float32),
            "precision": np.eye(2, dtype=np.float32),  # missing position axis
            "projection": np.eye(2, dtype=np.float32),
        },
    )
    with pytest.raises(BundleError, match="inconsistent|must be"):
        load_padim_bundle(bad)


class _FakeSession:
    def __init__(self, features):
        self.features = features

    def run(self, outputs, inputs):
        return [self.features]


def _runtime(tmp_path, features):
    manifest = {
        "name": "test-padim",
        "version": "1",
        "kind": "anomaly",
        "runtime": {"model_type": "padim"},
    }
    return PaDiMRuntime(
        _write_bundle(tmp_path),
        manifest,
        session_factory=lambda path: _FakeSession(features),
    )


def test_padim_runtime_scores(tmp_path):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    # Single patch [0,0] equals the Gaussian mean -> low score with norm_mean=2.
    matching = _runtime(tmp_path, np.zeros((1, 2, 1, 1), dtype=np.float32))
    assert matching.score(image) == pytest.approx(1 / (1 + np.exp(2.0)), abs=1e-5)
    far = _runtime(tmp_path, np.array([[[[3.0]], [[4.0]]]], dtype=np.float32))
    assert far.raw_score(image) == pytest.approx(5.0, abs=1e-4)
    assert far.score(image) > 0.9


def test_padim_runtime_rejects_patchcore_manifest(tmp_path):
    with pytest.raises(BundleError, match="padim"):
        PaDiMRuntime(
            _write_bundle(tmp_path),
            {"name": "x", "version": "1", "runtime": {"model_type": "patchcore"}},
            session_factory=lambda path: _FakeSession(np.zeros((1, 2, 1, 1), dtype=np.float32)),
        )
