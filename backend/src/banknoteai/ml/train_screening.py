"""Reproducible research screening; never a commercial authentication model.

Usage: python -m banknoteai.ml.train_screening manifest.json dataset-root output-dir
Install the optional ml dependencies in an isolated environment first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .dataset import DatasetManifest, _file_path, audit_dataset

LABELS = ["counterfeit", "genuine"]


def prepare_samples(manifest: DatasetManifest, root: Path, profile: str) -> dict:
    audit = audit_dataset(manifest, root)
    if not audit["training_metadata_checks_passed"]:
        raise ValueError(f"dataset is not eligible: {json.dumps(audit)}")
    selected = [
        s
        for s in manifest.samples
        if s.profile_key == profile
        and s.side == "front"
        and s.channel == "RGB_FRONT"
        and s.authenticity in LABELS
        and s.split != "quarantine"
        and s.derived_from is None
    ]
    partitions = {
        split: [s for s in selected if s.split == split]
        for split in ("train", "calibration", "validation", "test")
    }
    for split, rows in partitions.items():
        if {row.authenticity for row in rows} != set(LABELS):
            raise ValueError(f"{split} requires both genuine and counterfeit physical notes")
    return partitions


def image_tensor(path: Path, size: int = 224):
    import torch

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode dataset image: {path.name}")
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x, y = (size - rw) // 2, (size - rh) // 2
    canvas[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32).copy())


def make_model(architecture: str):
    import torch
    from torchvision.models import (
        convnext_tiny,
        densenet121,
        efficientnet_b3,
        efficientnet_v2_s,
        mobilenet_v3_large,
        mobilenet_v3_small,
        resnet18,
        resnet50,
    )

    if architecture == "mobilenet_v3_large":
        model = mobilenet_v3_large(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(LABELS))
    elif architecture == "mobilenet_v3_small":
        model = mobilenet_v3_small(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(LABELS))
    elif architecture == "efficientnet_v2_s":
        model = efficientnet_v2_s(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(LABELS))
    elif architecture == "efficientnet_b3":
        model = efficientnet_b3(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(LABELS))
    elif architecture == "resnet18":
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    elif architecture == "resnet50":
        model = resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(LABELS))
    elif architecture == "densenet121":
        model = densenet121(weights=None)
        model.classifier = torch.nn.Linear(model.classifier.in_features, len(LABELS))
    elif architecture == "convnext_tiny":
        model = convnext_tiny(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(LABELS))
    else:
        raise ValueError("unsupported architecture")
    return model


def note_logits(model, rows, root: Path):
    """Average views of each note: views never inflate the independent trial count."""
    import torch

    grouped = defaultdict(list)
    truths = {}
    model.eval()
    with torch.inference_mode():
        for row in rows:
            logits = model(image_tensor(_file_path(root, row.file_path))[None])[0]
            grouped[row.physical_note_id].append(logits)
            truths[row.physical_note_id] = LABELS.index(row.authenticity)
    keys = sorted(grouped)
    return (
        torch.stack([torch.stack(grouped[key]).mean(0) for key in keys]),
        torch.tensor([truths[key] for key in keys]),
    )


def metrics(logits, truths, temperature: float) -> dict:
    import torch

    probabilities = torch.softmax(logits / temperature, dim=1)
    predicted = probabilities.argmax(1)
    counts = [[int(((truths == a) & (predicted == b)).sum()) for b in range(2)] for a in range(2)]
    # Screening threshold is deliberately explicit, not presented as a commercial PASS.
    counterfeit = truths == 0
    false_genuine = int(((probabilities[:, 1] >= 0.99) & counterfeit).sum())
    n = int(counterfeit.sum())
    return {
        "physical_notes": len(truths),
        "confusion_matrix_true_rows": counts,
        "labels": LABELS,
        "accuracy": float((predicted == truths).float().mean()),
        "negative_log_likelihood": float(
            torch.nn.functional.cross_entropy(logits / temperature, truths)
        ),
        "counterfeit_notes": n,
        "counterfeit_screened_genuine_at_0_99": false_genuine,
        "zero_error_one_sided_95_upper_bound": 1 - 0.05 ** (1 / n)
        if n and false_genuine == 0
        else None,
        "commercial_passes": 0,
    }


def train(args) -> dict:
    import torch

    if args.epochs < 1 or args.batch_size < 2 or args.threads < 1:
        raise ValueError("require positive epochs/threads and batch size >= 2")
    raw = args.manifest.read_bytes()
    manifest = DatasetManifest.model_validate_json(raw)
    partitions = prepare_samples(manifest, args.root, args.profile)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(
            "output directory must be empty; existing experiments are never overwritten"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    model = make_model(args.architecture)
    if args.initial_weights:
        model.load_state_dict(
            torch.load(args.initial_weights, map_location="cpu", weights_only=True)
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    rows = partitions["train"]
    view_counts = Counter(row.physical_note_id for row in rows)
    class_counts = Counter(
        {
            label: len({row.physical_note_id for row in rows if row.authenticity == label})
            for label in LABELS
        }
    )
    weights = [
        1 / (view_counts[row.physical_note_id] * class_counts[row.authenticity]) for row in rows
    ]

    class Images(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            return image_tensor(_file_path(args.root, row.file_path)), LABELS.index(
                row.authenticity
            )

    loader = torch.utils.data.DataLoader(
        Images(),
        batch_size=args.batch_size,
        sampler=torch.utils.data.WeightedRandomSampler(
            weights, max(len(rows), args.batch_size), replacement=True
        ),
        num_workers=0,
        drop_last=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        logits, truth = note_logits(model, partitions["validation"], args.root)
        validation = metrics(logits, truth, 1.0)
        history.append(
            {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "validation": validation}
        )
        if validation["negative_log_likelihood"] < best_loss:
            best_loss = validation["negative_log_likelihood"]
            torch.save(model.state_dict(), args.output / "best.pt")
    model.load_state_dict(torch.load(args.output / "best.pt", weights_only=True))
    logits, truth = note_logits(model, partitions["calibration"], args.root)
    temperatures = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    temperature = min(
        temperatures, key=lambda t: metrics(logits, truth, t)["negative_log_likelihood"]
    )

    class Calibrated(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = model

        def forward(self, images):
            return self.network(images) / temperature

    export_path = args.output / "screening.onnx"
    calibrated = Calibrated().eval()
    torch.onnx.export(
        calibrated,
        torch.zeros(1, 3, 224, 224),
        str(export_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    artifact_sha = hashlib.sha256(export_path.read_bytes()).hexdigest()
    export_manifest = {
        "name": f"{args.architecture}-research-screening",
        "version": "1",
        "kind": "research_screening",
        "training_status": "EXPERIMENTAL",
        "commercial_release_approved": False,
        "artifact_sha256": artifact_sha,
        "dataset_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "profile_key": args.profile,
        "runtime": {
            "size": [224, 224],
            "resize_mode": "letterbox",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "labels": LABELS,
            "output_name": "logits",
            "output_type": "logits",
        },
    }
    from ..vision.onnx import OnnxRuntime

    runtime = OnnxRuntime(export_path, export_manifest)
    parity_error = 0.0
    # Real calibration images verify identical RGB, normalization, padding and CPU inference.
    for row in partitions["calibration"][:8]:
        path = _file_path(args.root, row.file_path)
        with torch.inference_mode():
            expected = torch.softmax(calibrated(image_tensor(path)[None]), dim=1)[0].numpy()
        actual = runtime.classify(cv2.imread(str(path)))
        parity_error = max(
            parity_error,
            float(np.max(np.abs(expected - np.asarray([actual[label] for label in LABELS])))),
        )
    if parity_error > 1e-4:
        raise ValueError(f"ONNX parity failed: {parity_error}")
    # The locked test partition is used once, after checkpoint and temperature selection.
    test_logits, test_truth = note_logits(model, partitions["test"], args.root)
    report = {
        "status": "EXPERIMENTAL",
        "architecture": args.architecture,
        "seed": args.seed,
        "torch": torch.__version__,
        "epochs": args.epochs,
        "initial_weights_sha256": hashlib.sha256(args.initial_weights.read_bytes()).hexdigest()
        if args.initial_weights
        else None,
        "history": history,
        "temperature": temperature,
        "temperature_method": "fixed grid NLL",
        "test": metrics(test_logits, test_truth, temperature),
        "onnx_max_probability_error": parity_error,
        "manifest": export_manifest,
        "commercial_release_approved": False,
        "limitations": [
            "RGB screening cannot verify physical security properties",
            "Metadata checks do not prove specimen authenticity or independence",
            "No OOD qualification, production threshold or commercial PASS",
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
        "--architecture",
        choices=[
            "mobilenet_v3_large",
            "mobilenet_v3_small",
            "efficientnet_v2_s",
            "efficientnet_b3",
            "resnet18",
            "resnet50",
            "densenet121",
            "convnext_tiny",
        ],
        default="mobilenet_v3_large",
    )
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = train(args)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "commercial_release_approved": False,
            }
        )
    )


if __name__ == "__main__":
    main()
