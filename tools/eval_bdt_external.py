"""Evaluate a trained authenticity bundle on an external BDT dataset.

The JaalTaka held-out split measures *in-dataset* generalisation. An
independently published, independently labelled dataset is a stronger check:
``Bangladeshi Counterfeit Currency Image Dataset`` (Mendeley
``10.17632/gzzz5nrvbn.1``, CC BY 4.0; 1,286 images — 1,199 genuine, 87
counterfeit; 500/1000 BDT) was published by a different team at Daffodil
International University.

Honesty constraints baked into this tool:

* It scores with the *deployment* runtime (``banknoteai.vision.onnx``), so
  preprocessing here is identical to production preprocessing.
* Labels and denominations are inferred from folder names only; images whose
  path carries neither a genuine nor a counterfeit token are skipped and
  counted, never guessed.
* If the external images are whole notes while the model was trained on
  security-feature segment views, that is a domain shift. The report records
  image-size statistics and labels itself an external diagnostic — its numbers
  are **not** comparable to the trainer's held-out per-view metrics, and a poor
  result there says something real about robustness.
* Both sources originate from the same university, so physical-note overlap
  between the external genuine set and JaalTaka training notes cannot be
  excluded from folder names alone. Treat results as corroboration, not proof.

Usage (from repository root, backend importable)::

    python tools/eval_bdt_external.py \
        --bundle .local/bdt-auth-out \
        --dataset-root C:/Users/hasan/jaaltaka/BCCID \
        --output reports/BCCID_EXTERNAL.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
GENUINE_TOKENS = {"genuine", "real", "original", "authentic", "valid"}
COUNTERFEIT_TOKENS = {"counterfeit", "fake", "forged", "fabricated"}


def _tokens(*parts: str) -> set[str]:
    tokens: set[str] = set()
    for part in parts:
        tokens.update(token for token in re.split(r"[^a-z0-9]+", part.lower()) if token)
    return tokens


def infer(path: Path, root: Path | None = None) -> tuple[int | None, int | None]:
    """Return (label 0=genuine/1=counterfeit or None, denomination or None).

    Only the path *relative to the dataset root* is considered, deepest folder
    first: dataset roots themselves may contain words like "Counterfeit"
    (e.g. "Bangladeshi Counterfeit Currency Image Dataset/.../500 BDT
    Genuine"), which must never override the actual class folder.
    """
    try:
        parts = path.relative_to(root).parts if root is not None else path.parts
    except ValueError:
        parts = path.parts
    label = None
    for part in reversed(parts):
        tokens = _tokens(part)
        if tokens & COUNTERFEIT_TOKENS:
            label = 1
            break
        if tokens & GENUINE_TOKENS:
            label = 0
            break
    denomination = None
    for part in reversed(parts):
        if denomination is not None:
            break
        for token in _tokens(part):
            if token in {"500", "1000"}:
                denomination = int(token)
                break
    return label, denomination


def discover(root: Path) -> tuple[list[tuple[Path, int, int | None]], int]:
    rows: list[tuple[Path, int, int | None]] = []
    skipped = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label, denomination = infer(path, root)
        if label is None:
            skipped += 1
            continue
        rows.append((path, label, denomination))
    return rows, skipped


def _metrics(pairs: list[tuple[int, float]], threshold: float = 0.5) -> dict:
    tp = sum(1 for y, p in pairs if y == 1 and p >= threshold)
    tn = sum(1 for y, p in pairs if y == 0 and p < threshold)
    fp = sum(1 for y, p in pairs if y == 0 and p >= threshold)
    fn = sum(1 for y, p in pairs if y == 1 and p < threshold)
    total = len(pairs) or 1
    return {
        "count": len(pairs),
        "accuracy": (tp + tn) / total,
        "genuine_specificity": tn / (tn + fp) if tn + fp else None,
        "counterfeit_recall": tp / (tp + fn) if tp + fn else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main() -> int:
    from banknoteai.vision.onnx import OnnxRuntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, required=True, help="dir with screening.onnx + manifest.json"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=0,
        help="debug: cap scored images per class (0 = all)",
    )
    args = parser.parse_args()

    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("runtime", {}).get("task") != "authenticity":
        raise SystemExit("bundle runtime.task is not 'authenticity'")
    # Trainer bundles are pre-registration (no version); the deployment runtime
    # expects a registered manifest. Bridge that locally without touching disk.
    runtime_manifest = {"version": "local-eval", **manifest}
    runtime = OnnxRuntime(args.bundle / "screening.onnx", runtime_manifest)

    rows, skipped = discover(args.dataset_root)
    if args.limit_per_class:
        limited: list[tuple[Path, int, int | None]] = []
        seen = {0: 0, 1: 0}
        for path, label, denomination in rows:
            if seen[label] < args.limit_per_class:
                limited.append((path, label, denomination))
                seen[label] += 1
        rows = limited
    if not rows:
        raise SystemExit(f"no labelled images found under {args.dataset_root}")

    scored: list[dict] = []
    widths: list[int] = []
    heights: list[int] = []
    for path, label, denomination in rows:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            skipped += 1
            continue
        heights.append(int(image.shape[0]))
        widths.append(int(image.shape[1]))
        prediction = runtime.classify(image)
        scored.append(
            {
                "file": str(path),
                "label": "counterfeit" if label == 1 else "genuine",
                "denomination": denomination,
                # This dataset's counterfeits are mostly augmented copies of a
                # handful of originals; keep the distinction visible in metrics.
                "augmented_file": path.name.lower().startswith("augmented"),
                "counterfeit_probability": round(float(prediction.get("counterfeit", 0.0)), 6),
            }
        )

    pairs = [
        (1 if row["label"] == "counterfeit" else 0, row["counterfeit_probability"])
        for row in scored
    ]
    by_denomination: dict[str, dict] = {}
    for denomination in sorted({row["denomination"] for row in scored if row["denomination"]}):
        subset = [
            (1 if row["label"] == "counterfeit" else 0, row["counterfeit_probability"])
            for row in scored
            if row["denomination"] == denomination
        ]
        by_denomination[str(denomination)] = _metrics(subset)

    by_augmented: dict[str, dict] = {}
    for name, predicate in (
        ("original_files_only", lambda row: not row["augmented_file"]),
        ("augmented_files_only", lambda row: row["augmented_file"]),
    ):
        subset = [
            (1 if row["label"] == "counterfeit" else 0, row["counterfeit_probability"])
            for row in scored
            if predicate(row)
        ]
        by_augmented[name] = _metrics(subset)

    covered = sorted(getattr(runtime, "denominations", set()))

    def _median(values: list[int]) -> float | None:
        import statistics

        return float(statistics.median(values)) if values else None

    report = {
        "scope": "EXTERNAL_DIAGNOSTIC - independent dataset, deployment preprocessing",
        "bundle": manifest.get("name"),
        "dataset_root": str(args.dataset_root),
        "model_denominations": covered,
        "images_scored": len(scored),
        "images_skipped_unlabelled_or_undecodable": skipped,
        "label_counts": {
            "genuine": sum(1 for row in scored if row["label"] == "genuine"),
            "counterfeit": sum(1 for row in scored if row["label"] == "counterfeit"),
        },
        "median_image_size": {"width": _median(widths), "height": _median(heights)},
        "overall_at_0.5": _metrics(pairs),
        "overall_at_profile_thresholds": {
            "counterfeit_threshold_0.8": _metrics(pairs, threshold=0.8),
            "note": "single-image application; multi-view aggregation (mean+max over 1-6 views) "
            "is a different operating point and is not reproduced here",
        },
        "by_denomination_at_0.5": by_denomination,
        "by_file_kind_at_0.5": by_augmented,
        "caveats": [
            (
                "External image framing (whole note vs segment view) may differ from training framing; "
                "see median_image_size."
            ),
            (
                "Both datasets originate from Daffodil International University; physical-note overlap "
                "with JaalTaka training notes cannot be excluded from folder names alone."
            ),
            (
                "Counterfeit sample is small (87 published files, most of them augmented copies of "
                "few originals); counterfeit recall has wide uncertainty. See by_file_kind_at_0.5."
            ),
            "This diagnostic does not convert the bundle into a commercial authentication claim.",
        ],
        "predictions": scored,
    }
    print(
        json.dumps(
            {
                "images_scored": report["images_scored"],
                "skipped": skipped,
                "overall_at_0.5": report["overall_at_0.5"],
                "by_denomination_at_0.5": by_denomination,
                "by_file_kind_at_0.5": by_augmented,
            },
            indent=2,
        )
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
