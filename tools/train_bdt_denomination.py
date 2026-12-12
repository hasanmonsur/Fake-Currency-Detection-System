"""Train a Bangladeshi taka denomination classifier (MobileNetV3-Small).

Default dataset: the CC0 Bangla-Money-Dataset (github.com/nsojib/Bangla-Money-Dataset:
1,646 training + 333 testing phone photos across 9 denominations), e.g. cloned to
``.local/bangla-money``. This model detects DENOMINATION only — it does not judge
authenticity. The vision pipeline compares its prediction with the profile's
denomination as the ``classifier.denomination`` evidence and the decision engine
still gates everything else. Held-out accuracy is measured on the dataset's own
Testing split and written to report.json; no generalisation claim beyond that
split is made (the dataset's own split may contain multiple photos of the same
physical note, so treat the number as an engineering benchmark, not a field
accuracy guarantee).

Usage (isolated ML environment, from repository root)::

    .local/ml-venv/Scripts/python tools/train_bdt_denomination.py \
        --dataset-root .local/bangla-money --output .local/bdt-denom-out --epochs 6

Outputs ``screening.onnx`` + ``manifest.json`` (registry-ready runtime config
with ``task: denomination``) + ``report.json`` in the output directory. Register
via the portal Models page or tools/register_demo_models.py with
``--profile-key BDT:100:2023`` (binding is a registry gate; the pipeline compares
the predicted denomination against whichever profile is being verified).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import cv2
import numpy as np

SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def letterbox_bgr(image: np.ndarray, size: int = SIZE) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x, y = (size - rw) // 2, (size - rh) // 2
    canvas[y : y + rh, x : x + rw] = cv2.resize(image, (rw, rh))
    return canvas


def to_tensor(canvas_bgr: np.ndarray):
    import torch

    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = ((rgb - MEAN) / STD).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))


def load_canvas(path: Path, *, augment: bool, rng: random.Random) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode {path}")
    canvas = letterbox_bgr(image)
    if augment:
        angle = rng.uniform(-6.0, 6.0)
        center = (SIZE / 2, SIZE / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, rng.uniform(0.95, 1.05))
        matrix[0, 2] += rng.uniform(-6, 6)
        matrix[1, 2] += rng.uniform(-6, 6)
        canvas = cv2.warpAffine(
            canvas, matrix, (SIZE, SIZE), borderValue=(114, 114, 114)
        )
        canvas = np.clip(canvas.astype(np.float32) * rng.uniform(0.85, 1.15), 0, 255).astype(
            np.uint8
        )
    return canvas


def collect(root: Path) -> dict[int, list[Path]]:
    classes: dict[int, list[Path]] = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        try:
            denom = int(folder.name)
        except ValueError:
            continue
        files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if files:
            classes[denom] = files
    return classes


def evaluate(model, rows, device) -> dict:
    """rows: list[(path, label_index)]; returns accuracy + confusion matrix."""
    import torch

    model.eval()
    correct = 0
    per_class_correct: dict[int, int] = {}
    per_class_total: dict[int, int] = {}
    confusion: dict[tuple[int, int], int] = {}
    with torch.no_grad():
        for path, label in rows:
            tensor = to_tensor(load_canvas(path, augment=False, rng=random.Random(0))).to(device)
            pred = int(model(tensor.unsqueeze(0)).argmax(dim=1).item())
            per_class_total[label] = per_class_total.get(label, 0) + 1
            if pred == label:
                correct += 1
                per_class_correct[label] = per_class_correct.get(label, 0) + 1
            confusion[(label, pred)] = confusion.get((label, pred), 0) + 1
    total = len(rows) or 1
    return {
        "accuracy": correct / total,
        "count": len(rows),
        "per_class_accuracy": {
            str(k): per_class_correct.get(k, 0) / v for k, v in sorted(per_class_total.items())
        },
        "confusion": [
            {"true": t, "predicted": p, "count": c}
            for (t, p), c in sorted(confusion.items())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import mobilenet_v3_small

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    train_root = args.dataset_root / "Training"
    test_root = args.dataset_root / "Testing"
    train_classes = collect(train_root)
    if not train_classes:
        raise SystemExit(f"no denomination folders found under {train_root}")
    denominations = sorted(train_classes)
    label_of = {d: i for i, d in enumerate(denominations)}

    rng = random.Random(args.seed)
    train_rows: list[tuple[Path, int]] = []
    val_rows: list[tuple[Path, int]] = []
    for denom, files in train_classes.items():
        shuffled = list(files)
        rng.shuffle(shuffled)
        cut = max(1, int(len(shuffled) * 0.9))
        train_rows += [(p, label_of[denom]) for p in shuffled[:cut]]
        val_rows += [(p, label_of[denom]) for p in shuffled[cut:]]
    test_classes = collect(test_root) if test_root.is_dir() else {}
    test_rows = [
        (p, label_of[d]) for d, files in sorted(test_classes.items()) if d in label_of for p in files
    ]
    if not test_rows:
        test_rows = val_rows
        print("WARNING: no Testing split found; evaluating on the validation split")

    class NoteDataset(Dataset):
        def __init__(self, rows, augment: bool):
            self.rows = rows
            self.augment = augment
            self.rng = random.Random(args.seed + (1 if augment else 0))

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            path, label = self.rows[index]
            canvas = load_canvas(path, augment=self.augment, rng=self.rng)
            return to_tensor(canvas), label

    try:
        model = mobilenet_v3_small(weights="IMAGENET1K_V1")
        pretrained = True
    except Exception as exc:  # noqa: BLE001 - offline fallback: train from scratch
        print(f"pretrained weights unavailable ({exc}); training from scratch")
        model = mobilenet_v3_small(weights=None)
        pretrained = False
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(denominations))
    model.to(device)

    train_loader = DataLoader(
        NoteDataset(train_rows, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val = -1.0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(targets)
        scheduler.step()
        val = evaluate(model, val_rows, device)
        print(
            f"epoch {epoch + 1}/{args.epochs} loss={total_loss / max(len(train_rows), 1):.4f} "
            f"val_accuracy={val['accuracy']:.4f}"
        )
        if val["accuracy"] > best_val:
            best_val = val["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    test_result = evaluate(model, test_rows, device)
    val_result = evaluate(model, val_rows, device)
    print("TEST:", json.dumps(test_result["accuracy"]))

    args.output.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, SIZE, SIZE)
    onnx_path = args.output / "screening.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )

    # Torch <-> ONNX parity on logits over a few held-out images.
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    with torch.no_grad():
        for path, _label in test_rows[:8]:
            tensor = to_tensor(load_canvas(path, augment=False, rng=random.Random(0)))
            torch_logits = model(tensor.unsqueeze(0)).numpy()[0]
            onnx_logits = session.run(None, {"image": tensor.unsqueeze(0).numpy()})[0][0]
            max_diff = max(max_diff, float(np.max(np.abs(torch_logits - onnx_logits))))

    labels = [str(d) for d in denominations]
    runtime = {
        "model_type": "mobilenet_v3_small",
        "size": [SIZE, SIZE],
        "resize_mode": "letterbox",
        "mean": MEAN,
        "std": STD,
        "labels": labels,
        "output_type": "logits",
        "task": "denomination",
    }
    (args.output / "manifest.json").write_text(
        json.dumps(
            {"name": "mobilenet_v3_small-bdt-denomination", "runtime": runtime}, indent=2
        ),
        encoding="utf-8",
    )
    report = {
        "dataset": {
            "source": "github.com/nsojib/Bangla-Money-Dataset",
            "license": "CC0-1.0",
            "train_images": len(train_rows),
            "validation_images": len(val_rows),
            "test_images": len(test_rows),
            "classes": labels,
            "note": "Denomination classification on the dataset's own splits; "
            "same-physical-note leakage across splits is possible, so this is an "
            "engineering benchmark, not a field accuracy guarantee.",
        },
        "pretrained_imagenet": pretrained,
        "epochs": args.epochs,
        "best_validation_accuracy": best_val,
        "validation": val_result,
        "test": test_result,
        "onnx_parity_max_abs_diff": max_diff,
        "status": "EXPERIMENTAL",
        "commercial_release_approved": False,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "test_accuracy": test_result["accuracy"], "parity_max_abs_diff": max_diff}, indent=2))


if __name__ == "__main__":
    main()
