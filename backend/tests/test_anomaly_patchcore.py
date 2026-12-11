"""PatchCore runtime/bundle contracts and screening architecture shapes (no weights)."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from banknoteai.vision.anomaly import (
    BundleError,
    PatchCoreRuntime,
    image_anomaly_scores,
    load_patchcore_bundle,
    patch_nn_distances,
)


def _write_bundle(tmp_path: Path, *, members: dict[str, bytes] | None = None) -> Path:
    bank = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    buffer = io.BytesIO()
    np.save(buffer, bank)
    payload = members or {
        "backbone.onnx": b"not-a-real-onnx-file",
        "memory_bank.npy": buffer.getvalue(),
        "config.json": json.dumps(
            {
                "size": [8, 8],
                "resize_mode": "stretch",
                "mean": [0, 0, 0],
                "std": [1, 1, 1],
                "norm_mean": 0.5,
                "norm_std": 0.25,
                "input_name": "image",
                "output_name": "features",
            }
        ).encode(),
    }
    bundle = tmp_path / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
    return bundle


def test_patch_nn_distances_identical_and_far():
    bank = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    identical = patch_nn_distances(np.array([[1.0, 0.0]], dtype=np.float32), bank)
    assert identical[0] == pytest.approx(0.0, abs=1e-6)
    opposite = patch_nn_distances(np.array([[-1.0, 0.0]], dtype=np.float32), bank)
    # Nearest bank entry is [0, 1] at distance sqrt(2), not [-1, 0]'s opposite [1, 0].
    assert opposite[0] == pytest.approx(float(np.sqrt(2.0)), abs=1e-5)


def test_image_anomaly_scores_monotonic_and_bounded():
    bank = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    _, low = image_anomaly_scores(
        np.array([[1.0, 0.0]], dtype=np.float32), bank, norm_mean=0.5, norm_std=0.25
    )
    raw_high, high = image_anomaly_scores(
        np.array([[-1.0, 0.0]], dtype=np.float32), bank, norm_mean=0.5, norm_std=0.25
    )
    assert raw_high == pytest.approx(float(np.sqrt(2.0)), abs=1e-5)
    assert 0.0 < low < 0.5 < high < 1.0


def test_bundle_loads_and_rejects_traversal(tmp_path):
    bundle = load_patchcore_bundle(_write_bundle(tmp_path))
    assert bundle.memory_bank.shape == (2, 2)
    assert bundle.config["output_name"] == "features"

    bank = np.array([[1.0, 0.0]], dtype=np.float32)
    buffer = io.BytesIO()
    np.save(buffer, bank)
    evil = _write_bundle(
        tmp_path,
        members={
            "backbone.onnx": b"x",
            "memory_bank.npy": buffer.getvalue(),
            "config.json": b"{}",
            "../evil.txt": b"boom",
        },
    )
    with pytest.raises(BundleError, match="unsafe"):
        load_patchcore_bundle(evil)


def test_bundle_rejects_missing_and_corrupt(tmp_path):
    incomplete = _write_bundle(tmp_path, members={"backbone.onnx": b"x"})
    with pytest.raises(BundleError, match="missing"):
        load_patchcore_bundle(incomplete)

    buffer = io.BytesIO()
    np.save(buffer, np.array([1.0, 2.0], dtype=np.float32))  # 1-D bank is invalid
    corrupt = _write_bundle(
        tmp_path,
        members={
            "backbone.onnx": b"x",
            "memory_bank.npy": buffer.getvalue(),
            "config.json": b"{}",
        },
    )
    with pytest.raises(BundleError, match="non-empty"):
        load_patchcore_bundle(corrupt)


class _FakeSession:
    def __init__(self, features):
        self.features = features

    def run(self, outputs, inputs):
        return [self.features]


def _runtime(tmp_path, features):
    manifest = {
        "name": "test-patchcore",
        "version": "1",
        "kind": "anomaly",
        "runtime": {"model_type": "patchcore"},
    }
    return PatchCoreRuntime(
        _write_bundle(tmp_path),
        manifest,
        session_factory=lambda path: _FakeSession(features),
    )


def test_patchcore_runtime_scores_matching_and_distant_patches(tmp_path):
    # Features [1, C=2, H=1, W=1]: single patch identical to a bank entry.
    matching = _runtime(tmp_path, np.array([[[[1.0]], [[0.0]]]], dtype=np.float32))
    assert matching.score(np.zeros((8, 8, 3), dtype=np.uint8)) < 0.5
    distant = _runtime(tmp_path, np.array([[[[-1.0]], [[0.0]]]], dtype=np.float32))
    assert distant.score(np.zeros((8, 8, 3), dtype=np.uint8)) > 0.9
    assert distant.raw_score(np.zeros((8, 8, 3), dtype=np.uint8)) == pytest.approx(
        float(np.sqrt(2.0)), abs=1e-5
    )


def test_patchcore_runtime_rejects_wrong_manifest_type(tmp_path):
    with pytest.raises(BundleError, match="patchcore"):
        PatchCoreRuntime(
            _write_bundle(tmp_path),
            {"name": "x", "version": "1", "runtime": {"model_type": "logits"}},
            session_factory=lambda path: _FakeSession(np.zeros((1, 2, 1, 1), dtype=np.float32)),
        )


def test_greedy_kcenter_coreset():
    from banknoteai.ml.train_anomaly import greedy_kcenter

    patches = np.eye(10, dtype=np.float32)
    assert greedy_kcenter(patches, 10, seed=1).shape == (10, 10)
    subset = greedy_kcenter(patches, 3, seed=1)
    assert subset.shape == (3, 10)
    # Every selected row is an original patch.
    for row in subset:
        assert any(np.allclose(row, original) for original in patches)


@pytest.mark.parametrize(
    "architecture",
    [
        "mobilenet_v3_large",
        "mobilenet_v3_small",
        "efficientnet_v2_s",
        "efficientnet_b3",
        "resnet18",
        "resnet50",
        "densenet121",
        "convnext_tiny",
    ],
)
def test_screening_architectures_forward_binary_logits(architecture):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from banknoteai.ml.train_screening import make_model

    model = make_model(architecture).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 64, 64))
    assert output.shape == (1, 2)
    assert np.all(np.isfinite(output.numpy()))


def test_patchcore_backbone_export_shapes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from banknoteai.ml.train_anomaly import make_feature_extractor

    for architecture in ("mobilenet_v3_large", "resnet18"):
        extractor = make_feature_extractor(architecture).eval()
        with torch.inference_mode():
            features = extractor(torch.zeros(1, 3, 224, 224))
        assert features.ndim == 4 and features.shape[0] == 1
        assert features.shape[2:] == (7, 7)
