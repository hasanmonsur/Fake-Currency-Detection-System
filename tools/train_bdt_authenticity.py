"""Train a Bangladeshi taka counterfeit (authenticity) classifier.

Dataset: JaalTaka (Data in Brief 2025, CC BY 4.0,
https://data.mendeley.com/datasets/2m7wk5cy4c/2). 1,390 note folders
(802 genuine / 588 counterfeit), six smartphone views per note, 500 and 1000
BDT. Genuine notes came from three Bangladesh government banks; counterfeit
notes were supplied by RAB for research.

Important honesty notes baked into this tool:

* The dataset's augmentation pipeline turned 649 physical notes into 1,390 note
  folders. A naive random split can therefore place augmented copies of the
  same physical note in both train and test. We split by note folder and then
  audit cross-split near-duplicates with a small perceptual fingerprint; the
  report records the raw *and* de-duplicated held-out accuracy.
* This model scores a single security-feature view at a time (the runtime
  aggregates several views). It is a research screening signal, never a
  commercial authentication claim.
* Only 500/1000 BDT exist in the dataset, from a single counterfeit source and
  a limited geographic genuine sample. Generalisation is not assumed.

Usage (isolated ML environment, from repository root)::

    .local/ml-venv/Scripts/python tools/train_bdt_authenticity.py \
        --dataset-root C:/Users/hasan/jaaltaka/JaalTaka \
        --output .local/bdt-auth-out --epochs 8

Outputs ``screening.onnx`` + ``manifest.json`` (``task: authenticity``) +
``report.json``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_NAMES = ["genuine", "counterfeit"]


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


def load_canvas(
    path: Path, *, augment: bool, rng: random.Random, cache: dict[str, str] | None = None
) -> np.ndarray:
    source = (cache or {}).get(str(path))
    image = cv2.imread(source or str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode {path}")
    canvas = letterbox_bgr(image)
    if augment:
        angle = rng.uniform(-7.0, 7.0)
        center = (SIZE / 2, SIZE / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, rng.uniform(0.95, 1.05))
        matrix[0, 2] += rng.uniform(-7, 7)
        matrix[1, 2] += rng.uniform(-7, 7)
        canvas = cv2.warpAffine(canvas, matrix, (SIZE, SIZE), borderValue=(114, 114, 114))
        gain = rng.uniform(0.85, 1.15)
        bias = rng.uniform(-12, 12)
        canvas = np.clip(canvas.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    return canvas


def _natural_key(path: Path):
    parts = re.split(r"(\d+)", path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _cache_name(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest() + ".jpg"


def prepare_canvas_cache(rows, cache_dir: Path) -> dict[str, str]:
    """Decode each source image once into a letterboxed 95%-quality canvas.

    The JaalTaka originals are large smartphone JPEGs; re-decoding all ~8k of
    them every epoch dominates CPU training time. The cache is derived purely
    from the source pixels (no augmentation), so it does not change what the
    model learns.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    todo: list[tuple[Path, Path]] = []
    for path, _label, _note in rows:
        target = cache_dir / _cache_name(path)
        mapping[str(path)] = str(target)
        if not target.exists():
            todo.append((path, target))

    def encode(item: tuple[Path, Path]) -> None:
        source, target = item
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            print(f"warning: cannot decode {source}")
            return
        canvas = letterbox_bgr(image)
        cv2.imwrite(str(target), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

    if todo:
        print(f"building canvas cache: {len(todo)} images -> {cache_dir}")
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(encode, todo))
    return mapping


def discover_class_dirs(root: Path) -> list[tuple[Path, int]]:
    """Find every real_notes/fake_notes directory and map it to a label."""
    found: list[tuple[int, Path]] = []
    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue
        name = folder.name.lower()
        if name in ("real_notes", "real", "genuine", "genuine_notes"):
            found.append((0, folder))
        elif name in ("fake_notes", "fake", "counterfeit", "counterfeit_notes"):
            found.append((1, folder))
    # deepest/most-populated first, de-duplicate nested matches by keeping leaves
    unique: dict[Path, int] = {}
    for label, folder in found:
        unique.setdefault(folder.resolve(), label)
    return sorted(unique.items(), key=lambda item: str(item[0]))


def collect_notes(root: Path) -> list[dict]:
    """Return [{label, folder, images}] with every note folder that has images."""
    notes: list[dict] = []
    seen: set[Path] = set()
    for class_dir, label in discover_class_dirs(root):
        for note_dir in sorted(class_dir.iterdir()):
            if not note_dir.is_dir() or note_dir.resolve() in seen:
                continue
            images = sorted(
                (
                    p
                    for p in note_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                ),
                key=_natural_key,
            )
            if not images:
                continue
            seen.add(note_dir.resolve())
            notes.append({"label": label, "folder": note_dir, "images": images})
    return notes


def fingerprint(images: list[Path], tile: int = 128) -> np.ndarray | None:
    """Normalised 64x64 grayscale collage used only for duplicate auditing.

    Resolution is deliberately higher than a thumbnail: at 32x32 two different
    notes of the same design score as near-identical, which would flag genuine
    distinct notes as augmented copies. At 64x64 the serial-number and wear
    detail survives, so augmented copies of one physical note cluster far above
    different notes of the same denomination.
    """
    tiles: list[np.ndarray] = []
    for path in images[:6]:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        tiles.append(cv2.resize(image, (tile, tile)))
    if not tiles:
        return None
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    collage = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    gray = cv2.cvtColor(collage, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64)).astype(np.float32)
    small = (small - small.mean()) / (small.std() + 1e-6)
    vector = small.reshape(-1)
    norm = np.linalg.norm(vector) + 1e-9
    return (vector / norm).astype(np.float32)


def stratified_split(notes: list[dict], seed: int) -> tuple[list, list, list]:
    rng = random.Random(seed)
    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for label in (0, 1):
        subset = [n for n in notes if n["label"] == label]
        rng.shuffle(subset)
        n_train = int(len(subset) * 0.70)
        n_val = int(len(subset) * 0.15)
        train += subset[:n_train]
        val += subset[n_train : n_train + n_val]
        test += subset[n_train + n_val :]
    return train, val, test


def dedup_flags(
    train_notes: list[dict], eval_notes: list[dict], threshold: float
) -> tuple[list[bool], dict]:
    """Flag eval notes that are near-duplicates of a train note (augmentation leakage)."""
    train_vectors = [n["fingerprint"] for n in train_notes if n.get("fingerprint") is not None]
    if not train_vectors:
        return [False] * len(eval_notes), {"duplicates": 0, "checked": 0}
    matrix = np.vstack(train_vectors)
    flags: list[bool] = []
    best: list[float] = []
    for note in eval_notes:
        vector = note.get("fingerprint")
        if vector is None:
            flags.append(False)
            best.append(0.0)
            continue
        sims = matrix @ vector
        top = float(np.max(sims))
        best.append(top)
        flags.append(top >= threshold)
    best_arr = np.asarray(best, dtype=np.float32)
    edges = [0.0, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0001]
    histogram = {
        f"{lo:.3f}-{min(hi, 1.0):.3f}": int(((best_arr >= lo) & (best_arr < hi)).sum())
        for lo, hi in itertools.pairwise(edges)
    }
    return flags, {
        "threshold": threshold,
        "checked": len(eval_notes),
        "duplicates": int(sum(flags)),
        "similarity_min": float(best_arr.min()) if best_arr.size else None,
        "similarity_median": float(np.median(best_arr)) if best_arr.size else None,
        "similarity_max": float(best_arr.max()) if best_arr.size else None,
        "similarity_p95": float(np.percentile(best_arr, 95)) if best_arr.size else None,
        "similarity_histogram": histogram,
    }


def evaluate_per_view(
    model, rows, device, cache: dict[str, str] | None = None, gain: float = 1.0
) -> dict:
    import torch

    model.eval()
    probs: list[float] = []
    labels: list[int] = []
    notes: list[str] = []
    correct = 0
    with torch.no_grad():
        for path, label, note_id in rows:
            canvas = load_canvas(path, augment=False, rng=random.Random(0), cache=cache)
            if gain != 1.0:
                canvas = np.clip(canvas.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            tensor = to_tensor(canvas).to(device)
            logits = model(tensor.unsqueeze(0))
            prob = float(torch.softmax(logits, dim=1)[0, 1].item())
            probs.append(prob)
            labels.append(label)
            notes.append(note_id)
            correct += int((prob >= 0.5) == bool(label))
    total = len(rows) or 1
    result = {
        "count": len(rows),
        "accuracy": correct / total,
        "probs": probs,
        "labels": labels,
        "notes": notes,
    }
    return result


def _binary_metrics(labels: list[int], preds: list[int]) -> dict:
    tp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(len(labels), 1)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "count": len(labels),
    }


def note_level_metrics(
    probs: list[float], labels: list[int], notes: list[str], threshold=0.5
) -> dict:
    grouped: dict[str, list[tuple[float, int]]] = {}
    for prob, label, note in zip(probs, labels, notes, strict=True):
        grouped.setdefault(note, []).append((prob, label))
    note_probs: list[float] = []
    note_labels: list[int] = []
    for items in grouped.values():
        note_probs.append(float(np.mean([p for p, _ in items])))
        note_labels.append(items[0][1])
    preds = [1 if p >= threshold else 0 for p in note_probs]
    metrics = _binary_metrics(note_labels, preds)
    metrics["aggregation"] = "mean counterfeit probability over available views"
    metrics["threshold"] = threshold
    return {"metrics": metrics, "note_probs": note_probs, "note_labels": note_labels}


def threshold_sweep(note_probs: list[float], note_labels: list[int]) -> dict:
    rows = []
    for t in [round(x * 0.05, 2) for x in range(1, 20)]:
        m = _binary_metrics(note_labels, [1 if p >= t else 0 for p in note_probs])
        rows.append(
            {
                "threshold": t,
                **{k: m[k] for k in ("accuracy", "precision", "recall", "specificity", "f1")},
            }
        )
    return {"rows": rows}


def pick_thresholds(note_probs: list[float], note_labels: list[int]) -> dict:
    """Choose screening-oriented operating points from validation notes.

    counterfeit_threshold: lowest threshold with counterfeit recall >= 0.95
    genuine_threshold: highest threshold with genuine recall (specificity) >= 0.95
    If the 0.95 targets are unreachable, fall back to the best-F1 thresholds.
    """

    def metrics_at(t: float) -> dict:
        return _binary_metrics(note_labels, [1 if p >= t else 0 for p in note_probs])

    candidates = [round(0.50 + 0.01 * i, 2) for i in range(46)]  # 0.50..0.95
    counterfeit_ok = [t for t in candidates if metrics_at(t)["recall"] >= 0.95]
    genuine_candidates = [round(0.05 + 0.01 * i, 2) for i in range(46)]  # 0.05..0.50
    genuine_ok = [t for t in genuine_candidates if metrics_at(t)["specificity"] >= 0.95]
    if counterfeit_ok and genuine_ok:
        return {
            "counterfeit_threshold": min(counterfeit_ok),
            "genuine_threshold": max(genuine_ok),
            "counterfeit_at": metrics_at(min(counterfeit_ok)),
            "genuine_at": metrics_at(max(genuine_ok)),
            "target": "counterfeit recall >= 0.95 and genuine specificity >= 0.95 on validation notes",
        }
    best = max(candidates, key=lambda t: metrics_at(t)["f1"])
    return {
        "counterfeit_threshold": best,
        "genuine_threshold": best,
        "counterfeit_at": metrics_at(best),
        "genuine_at": metrics_at(best),
        "target": "0.95 targets unreachable; best-F1 fallback",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threads", type=int, default=6, help="CPU inference/training threads (default 6)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="stop after N epochs without improvement (0 disables)",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.99,
        help="cosine similarity above which a held-out note is treated as an augmented duplicate of a training note",
    )
    parser.add_argument("--max-notes", type=int, default=0, help="debug: limit notes per class")
    parser.add_argument(
        "--denominations",
        default="500,1000",
        help="comma-separated denominations this model covers (JaalTaka only has 500 and 1000)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="where to store decoded 224px canvases (default: <output>/canvas-cache)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="disable the decoded-canvas cache (slower; decodes the originals every epoch)",
    )
    args = parser.parse_args()
    try:
        args.denominations = [
            int(value) for value in str(args.denominations).split(",") if value.strip()
        ]
    except ValueError as exc:
        raise SystemExit("--denominations must be comma-separated integers") from exc
    if not args.denominations:
        raise SystemExit("--denominations must name at least one denomination")

    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import mobilenet_v3_small

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    notes = collect_notes(args.dataset_root)
    if not notes:
        raise SystemExit(f"no real_notes/fake_notes note folders found under {args.dataset_root}")
    if args.max_notes:
        limited: list[dict] = []
        for label in (0, 1):
            limited += [n for n in notes if n["label"] == label][: args.max_notes]
        notes = limited

    def _attach_fingerprint(note: dict) -> dict:
        note["fingerprint"] = fingerprint(note["images"])
        return note

    # Decoding 8,340 large JPEGs single-threaded took ~20 minutes; cv2 decode
    # releases the GIL, so parallelise (order-preserving map).
    with ThreadPoolExecutor(max_workers=8) as pool:
        notes = list(pool.map(_attach_fingerprint, notes))
    print(f"fingerprints computed for {len(notes)} notes", flush=True)

    counts = {
        "genuine": sum(1 for n in notes if n["label"] == 0),
        "counterfeit": sum(1 for n in notes if n["label"] == 1),
        "images": sum(len(n["images"]) for n in notes),
    }
    print(f"notes: {len(notes)} {counts}")

    train_notes, val_notes, test_notes = stratified_split(notes, args.seed)
    val_flags, val_dedup = dedup_flags(train_notes, val_notes, args.dedup_threshold)
    test_flags, test_dedup = dedup_flags(train_notes, test_notes, args.dedup_threshold)
    print(f"split notes: train={len(train_notes)} val={len(val_notes)} test={len(test_notes)}")
    print(f"test near-duplicates of train: {test_dedup['duplicates']}/{len(test_notes)}")

    args.output.mkdir(parents=True, exist_ok=True)
    split_record = {
        "seed": args.seed,
        "policy": "stratified by class at the note-folder level (never by image)",
        "train": sorted(f"{n['label']}:{n['folder'].name}" for n in train_notes),
        "validation": sorted(f"{n['label']}:{n['folder'].name}" for n in val_notes),
        "heldout": sorted(f"{n['label']}:{n['folder'].name}" for n in test_notes),
        "heldout_flagged_as_train_duplicate": sorted(
            note_id
            for note_id, flag in (
                (f"{n['label']}:{n['folder'].name}", flag)
                for n, flag in zip(test_notes, test_flags, strict=True)
            )
            if flag
        ),
        "dedup_threshold": args.dedup_threshold,
    }
    (args.output / "split.json").write_text(json.dumps(split_record, indent=2), encoding="utf-8")

    def rows_for(
        selected: list[dict], flags: list[bool] | None = None
    ) -> list[tuple[Path, int, str]]:
        rows = []
        for index, note in enumerate(selected):
            if flags is not None and flags[index]:
                continue
            note_id = f"{note['label']}:{note['folder'].name}"
            rows += [(path, note["label"], note_id) for path in note["images"]]
        return rows

    train_rows = rows_for(train_notes)
    val_rows = rows_for(val_notes)
    test_rows = rows_for(test_notes)
    test_clean_rows = rows_for(test_notes, test_flags)
    val_clean_rows = rows_for(val_notes, val_flags)
    if not train_rows:
        raise SystemExit("training split is empty")
    if not val_rows or not test_rows:
        raise SystemExit(
            "the validation or held-out split is empty; supply at least ~20 notes "
            "per class so a 70/15/15 split is meaningful"
        )

    canvas_cache: dict[str, str] | None = None
    if not args.no_cache:
        cache_dir = args.cache_dir or (args.output / "canvas-cache")
        all_rows = list({(p, y, n) for p, y, n in train_rows + val_rows + test_rows})
        canvas_cache = prepare_canvas_cache(all_rows, cache_dir)

    class NoteDataset(Dataset):
        def __init__(self, rows, augment: bool):
            self.rows = rows
            self.augment = augment
            self.rng = random.Random(args.seed + (1 if augment else 0))

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            path, label, _note = self.rows[index]
            canvas = load_canvas(path, augment=self.augment, rng=self.rng, cache=canvas_cache)
            return to_tensor(canvas), label

    try:
        model = mobilenet_v3_small(weights="IMAGENET1K_V1")
        pretrained = True
    except Exception as exc:  # noqa: BLE001 - offline fallback
        print(f"pretrained weights unavailable ({exc}); training from scratch")
        model = mobilenet_v3_small(weights=None)
        pretrained = False
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 2)
    model.to(device)

    label_counts = [max(1, sum(1 for _p, y, _n in train_rows if y == c)) for c in (0, 1)]
    total = label_counts[0] + label_counts[1]
    class_weights = torch.tensor(
        [total / (2 * label_counts[0]), total / (2 * label_counts[1])], dtype=torch.float32
    ).to(device)

    train_loader = DataLoader(
        NoteDataset(train_rows, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    best_val = -1.0
    best_state = None
    stale = 0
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
        val = evaluate_per_view(model, val_rows, device, canvas_cache)
        val_notes_eval = note_level_metrics(val["probs"], val["labels"], val["notes"])
        val_acc = val_notes_eval["metrics"]["accuracy"]
        print(
            f"epoch {epoch + 1}/{args.epochs} loss={total_loss / max(len(train_rows), 1):.4f} "
            f"val_view_acc={val['accuracy']:.4f} val_note_acc={val_acc:.4f}",
            flush=True,
        )
        if val_acc > best_val:
            best_val = val_acc
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
            # Persist immediately: a killed run must not lose the best weights.
            torch.save(best_state, args.output / "best_state.pt")
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                print(f"early stop: no held-out note improvement for {stale} epoch(s)")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    val = evaluate_per_view(model, val_rows, device, canvas_cache)
    val_note = note_level_metrics(val["probs"], val["labels"], val["notes"])
    thresholds = pick_thresholds(val_note["note_probs"], val_note["note_labels"])

    test = evaluate_per_view(model, test_rows, device, canvas_cache)
    test_note = note_level_metrics(test["probs"], test["labels"], test["notes"])
    clean = (
        evaluate_per_view(model, test_clean_rows, device, canvas_cache) if test_clean_rows else None
    )
    clean_note = (
        note_level_metrics(clean["probs"], clean["labels"], clean["notes"]) if clean else None
    )
    val_clean = (
        evaluate_per_view(model, val_clean_rows, device, canvas_cache) if val_clean_rows else None
    )
    val_clean_note = (
        note_level_metrics(val_clean["probs"], val_clean["labels"], val_clean["notes"])
        if val_clean
        else None
    )

    print("TEST raw:", json.dumps(test_note["metrics"]["accuracy"]))
    if clean_note:
        print("TEST dedup:", json.dumps(clean_note["metrics"]["accuracy"]))

    # Exposure robustness: a classifier that only learned one camera's white
    # balance collapses under a small gain shift. Record it instead of hiding it.
    brightness_shift: dict[str, dict] = {}
    for gain in (0.85, 1.15):
        shifted = evaluate_per_view(model, test_rows, device, canvas_cache, gain=gain)
        brightness_shift[f"gain_{gain}"] = note_level_metrics(
            shifted["probs"], shifted["labels"], shifted["notes"]
        )["metrics"]
        print(f"TEST gain {gain}: {brightness_shift[f'gain_{gain}']['accuracy']:.4f}")

    duplicate_notes = set(split_record["heldout_flagged_as_train_duplicate"])
    grouped_views: dict[str, list[float]] = {}
    grouped_label: dict[str, int] = {}
    for prob, label, note in zip(test["probs"], test["labels"], test["notes"], strict=True):
        grouped_views.setdefault(note, []).append(prob)
        grouped_label[note] = label
    heldout_predictions = [
        {
            "note": note,
            "label": CLASS_NAMES[grouped_label[note]],
            "mean_counterfeit": round(float(np.mean(probs)), 6),
            "predicted": "counterfeit" if float(np.mean(probs)) >= 0.5 else "genuine",
            "views": len(probs),
            "flagged_train_duplicate": note in duplicate_notes,
        }
        for note, probs in sorted(grouped_views.items())
    ]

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

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    with torch.no_grad():
        for path, _label, _note in test_rows[:8]:
            tensor = to_tensor(
                load_canvas(path, augment=False, rng=random.Random(0), cache=canvas_cache)
            )
            torch_logits = model(tensor.unsqueeze(0)).numpy()[0]
            onnx_logits = session.run(None, {"image": tensor.unsqueeze(0).numpy()})[0][0]
            max_diff = max(max_diff, float(np.max(np.abs(torch_logits - onnx_logits))))

    runtime = {
        "model_type": "mobilenet_v3_small",
        "size": [SIZE, SIZE],
        "resize_mode": "letterbox",
        "mean": MEAN,
        "std": STD,
        "labels": CLASS_NAMES,
        "output_type": "logits",
        "task": "authenticity",
        # The model abstains on any denomination outside this set, so it can
        # never score a 10/100 taka note as if it were a trained class.
        "denominations": args.denominations,
    }
    (args.output / "manifest.json").write_text(
        json.dumps({"name": "mobilenet_v3_small-bdt-authenticity", "runtime": runtime}, indent=2),
        encoding="utf-8",
    )

    report = {
        "dataset": {
            "source": "JaalTaka v2, Mendeley Data 10.17632/2m7wk5cy4c.2",
            "license": "CC BY 4.0",
            "doi": "10.1016/j.dib.2025.112377",
            "notes": len(notes),
            "images": counts["images"],
            "class_notes": {
                "genuine": counts["genuine"],
                "counterfeit": counts["counterfeit"],
            },
            "denominations": [500, 1000],
            "views_per_note": 6,
            "split": "note-folder stratified 70/15/15",
            "leakage_audit": {
                "validation": val_dedup,
                "test": test_dedup,
                "note": "the dataset augments 649 physical notes into 1,390 note folders; "
                "raw held-out metrics may include augmented copies of training notes. "
                "The deduplicated metrics exclude held-out notes whose collage fingerprint "
                "is at/above the cosine threshold of a training note.",
            },
        },
        "pretrained_imagenet": pretrained,
        "epochs": args.epochs,
        "best_validation_note_accuracy": best_val,
        "validation_view": {
            "accuracy": val["accuracy"],
            "count": val["count"],
        },
        "validation_note_raw": val_note["metrics"],
        "validation_note_dedup": val_clean_note["metrics"] if val_clean_note else None,
        "test_view": {"accuracy": test["accuracy"], "count": test["count"]},
        "test_note_raw": test_note["metrics"],
        "test_note_dedup": clean_note["metrics"] if clean_note else None,
        "heldout_brightness_shift": brightness_shift,
        "heldout_predictions": heldout_predictions,
        "validation_thresholds": thresholds,
        "validation_threshold_sweep": threshold_sweep(
            val_note["note_probs"], val_note["note_labels"]
        ),
        "onnx_parity_max_abs_diff": max_diff,
        "runtime_labels": CLASS_NAMES,
        "status": "EXPERIMENTAL",
        "commercial_release_approved": False,
        "limitations": [
            "500/1000 BDT only; counterfeit notes came from a single source (RAB).",
            "Augmentation-built counterfeits may not represent real-world variation.",
            "Genuine sample is geographically limited; generalisation is unproven.",
            "Single-view scoring; deployment aggregates multiple security-feature views.",
            "Screening signal only; never a commercial authentication claim.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "test_view_accuracy": test["accuracy"],
                "test_note_accuracy_raw": test_note["metrics"]["accuracy"],
                "test_note_accuracy_dedup": clean_note["metrics"]["accuracy"]
                if clean_note
                else None,
                "parity_max_abs_diff": max_diff,
                "thresholds": {
                    "counterfeit": thresholds["counterfeit_threshold"],
                    "genuine": thresholds["genuine_threshold"],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
