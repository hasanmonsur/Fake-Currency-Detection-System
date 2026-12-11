"""Build a PatchCore-style anomaly bundle from genuine captures only.

Usage: python -m banknoteai.ml.train_anomaly manifest.json dataset-root output-dir --profile KEY
Install the optional ml dependencies in an isolated environment first.

The backbone is a feature extractor (MobileNetV3-Large final feature map, or
ResNet-18 layer3+layer4). Genuine patch embeddings from the train partition are
coreset-subsampled (greedy k-center) into a bounded memory bank; held-out
genuine calibration images fit the score normalisation. Counterfeit samples,
when present, are scored for the report only and never enter the bank.
This produces a research bundle; it is not a validated anomaly detector.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..vision.anomaly import normalize_rows, patch_nn_distances
from .dataset import DatasetManifest, _file_path, audit_dataset
from .train_screening import image_tensor

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def make_feature_extractor(architecture: str):
    import torch
    from torchvision.models import mobilenet_v3_large, resnet18

    class MobileNetFeatures(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.features = backbone.features

        def forward(self, images):
            return self.features(images)

    class ResNetFeatures(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.conv1 = backbone.conv1
            self.bn1 = backbone.bn1
            self.relu = backbone.relu
            self.maxpool = backbone.maxpool
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4
            self.pool = torch.nn.AdaptiveAvgPool2d((7, 7))

        def forward(self, images):
            x = self.maxpool(self.relu(self.bn1(self.conv1(images))))
            x = self.layer1(x)
            x = self.layer2(x)
            layer3 = self.layer3(x)
            layer4 = self.layer4(layer3)
            return torch.cat([self.pool(layer3), layer4], dim=1)

    if architecture == "mobilenet_v3_large":
        return MobileNetFeatures(mobilenet_v3_large(weights=None))
    if architecture == "resnet18":
        return ResNetFeatures(resnet18(weights=None))
    raise ValueError("unsupported architecture")


def _load_backbone_weights(extractor, architecture: str, weights_path: Path) -> None:
    import torch

    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if architecture == "mobilenet_v3_large":
        # Accept a train_screening checkpoint (classifier head may differ).
        missing, unexpected = extractor.load_state_dict(state, strict=False)
        allowed_missing = [k for k in missing if k.startswith("classifier")]
        allowed_unexpected = [k for k in unexpected if k.startswith("classifier")]
        if len(allowed_missing) != len(missing) or len(allowed_unexpected) != len(unexpected):
            raise ValueError(f"checkpoint does not match {architecture} backbone")
    else:
        extractor.load_state_dict(state, strict=False)


def extract_patches(extractor, rows, root: Path) -> dict[str, np.ndarray]:
    import torch

    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    extractor.eval()
    with torch.inference_mode():
        for row in rows:
            tensor = image_tensor(_file_path(root, row.file_path), IMAGE_SIZE)[None]
            features = extractor(tensor)[0].numpy()  # [C, H, W]
            patches = features.reshape(features.shape[0], -1).T.astype(np.float32)
            grouped[row.physical_note_id].append(normalize_rows(patches))
    return {note: np.vstack(parts) for note, parts in grouped.items()}


def greedy_kcenter(patches: np.ndarray, budget: int, *, seed: int) -> np.ndarray:
    """Greedy k-center coreset: repeatedly add the point farthest from the selected set."""
    count = patches.shape[0]
    if budget >= count:
        return patches
    rng = np.random.default_rng(seed)
    points = patches.astype(np.float64)
    norms_sq = np.sum(points**2, axis=1)
    selected = [int(rng.integers(count))]
    min_dist_sq = norms_sq + norms_sq[selected[0]] - 2.0 * (points @ points[selected[0]])
    for _ in range(budget - 1):
        nxt = int(np.argmax(min_dist_sq))
        selected.append(nxt)
        dist_sq = norms_sq + norms_sq[nxt] - 2.0 * (points @ points[nxt])
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
    return patches[selected]


def _image_raw_score(patches: np.ndarray, bank: np.ndarray) -> float:
    distances = patch_nn_distances(normalize_rows(patches), normalize_rows(bank))
    return float(distances.max()) if distances.size else 0.0


def _select(manifest: DatasetManifest, root: Path, profile: str) -> dict:
    audit = audit_dataset(manifest, root)
    if not audit["training_metadata_checks_passed"]:
        raise ValueError(f"dataset is not eligible: {json.dumps(audit)}")

    def rows(split: str, authenticity: str):
        return [
            s
            for s in manifest.samples
            if s.profile_key == profile
            and s.side == "front"
            and s.channel == "RGB_FRONT"
            and s.authenticity == authenticity
            and s.split == split
            and s.derived_from is None
        ]

    partitions = {
        "train_genuine": rows("train", "genuine"),
        "calibration_genuine": rows("calibration", "genuine"),
        "counterfeit": [
            s
            for s in manifest.samples
            if s.profile_key == profile
            and s.side == "front"
            and s.channel == "RGB_FRONT"
            and s.authenticity == "counterfeit"
            and s.split in ("calibration", "validation", "test")
            and s.derived_from is None
        ],
    }
    if not partitions["train_genuine"]:
        raise ValueError("no genuine train captures for this profile")
    if not partitions["calibration_genuine"]:
        raise ValueError("no genuine calibration captures for this profile")
    return partitions


def build(args) -> dict:
    import torch

    if args.coreset_size < 1 or args.seed < 0 or args.threads < 1:
        raise ValueError("require positive coreset size/threads and seed >= 0")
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

    train_patches_by_note = extract_patches(extractor, partitions["train_genuine"], args.root)
    all_patches = np.vstack(list(train_patches_by_note.values()))
    bank = greedy_kcenter(all_patches, args.coreset_size, seed=args.seed).astype(np.float32)

    calibration_scores = []
    calibration_patches = extract_patches(extractor, partitions["calibration_genuine"], args.root)
    for patches in calibration_patches.values():
        calibration_scores.append(_image_raw_score(patches, bank))
    norm_mean = float(np.mean(calibration_scores))
    norm_std = float(np.std(calibration_scores)) or 1.0

    counterfeit_scores = []
    if partitions["counterfeit"]:
        for patches in extract_patches(extractor, partitions["counterfeit"], args.root).values():
            counterfeit_scores.append(_image_raw_score(patches, bank))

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

    # CPU parity: torch patches vs exported ONNX patches on calibration images.
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    parity_error = 0.0
    sample_rows = partitions["calibration_genuine"][:2]
    with torch.inference_mode():
        for row in sample_rows:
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
        "patch_level": "final_feature_map",
        "simplifications": [
            "single-scale features",
            "max patch NN distance without density reweighting",
        ],
    }
    bank_buffer = io.BytesIO()
    np.save(bank_buffer, bank)
    bundle_path = args.output / "patchcore_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(onnx_path, "backbone.onnx")
        archive.writestr("memory_bank.npy", bank_buffer.getvalue())
        archive.writestr("config.json", json.dumps(config, indent=2))

    artifact_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    export_manifest = {
        "name": f"{args.architecture}-patchcore-research",
        "version": "1",
        "kind": "anomaly",
        "training_status": "EXPERIMENTAL",
        "commercial_release_approved": False,
        "artifact_sha256": artifact_sha,
        "dataset_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "profile_key": args.profile,
        "runtime": {
            "model_type": "patchcore",
            "size": [IMAGE_SIZE, IMAGE_SIZE],
            "resize_mode": "letterbox",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "output_name": "features",
            "backbone": "backbone.onnx",
            "memory_bank": "memory_bank.npy",
        },
    }
    report = {
        "status": "EXPERIMENTAL",
        "architecture": args.architecture,
        "seed": args.seed,
        "initial_weights_sha256": hashlib.sha256(args.initial_weights.read_bytes()).hexdigest()
        if args.initial_weights
        else None,
        "genuine_train_notes": len(train_patches_by_note),
        "genuine_calibration_notes": len(calibration_patches),
        "patches_collected": int(all_patches.shape[0]),
        "coreset_size": int(bank.shape[0]),
        "calibration_raw_scores": calibration_scores,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "counterfeit_raw_scores_report_only": counterfeit_scores,
        "onnx_max_feature_error": parity_error,
        "manifest": export_manifest,
        "commercial_release_approved": False,
        "limitations": [
            "Backbone weights are only as good as their provenance; random init is smoke-only",
            "Single-scale PatchCore simplification; no density reweighting",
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
    parser.add_argument("--coreset-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = build(args)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "coreset_size": report["coreset_size"],
                "commercial_release_approved": False,
            }
        )
    )


if __name__ == "__main__":
    main()
