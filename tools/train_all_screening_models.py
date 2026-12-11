"""Train every supported screening architecture on the given dataset manifest.

Reproducibility helper for the model zoo: loops the architectures supported by
``banknoteai.ml.train_screening`` (skipping any whose output directory already
exists) and writes a summary with per-architecture test metrics and ONNX
parity. Engineering/demo training only — the dataset decides what the models
actually learn; synthetic fixtures from ``tools/verify_ml_pipeline.py`` teach
nothing about real banknotes.

Usage (isolated ML environment, from repository root)::

    python tools/train_all_screening_models.py \
        --manifest .local/ml-smoke/manifest.json --root .local/ml-smoke \
        --output-root .local/all-models --profile TEST:1:NO-NOTES
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2  # noqa: F401  (fail fast with a clear error if the ML env is incomplete)

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))
from banknoteai.ml.train_screening import train

ARCHITECTURES = [
    "mobilenet_v3_large",
    "mobilenet_v3_small",
    "efficientnet_v2_s",
    "efficientnet_b3",
    "resnet18",
    "resnet50",
    "densenet121",
    "convnext_tiny",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--architectures", default=",".join(ARCHITECTURES))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    selected = [a.strip() for a in args.architectures.split(",") if a.strip()]
    unknown = [a for a in selected if a not in ARCHITECTURES]
    if unknown:
        raise SystemExit(f"unsupported architectures: {unknown}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for architecture in selected:
        output = args.output_root / architecture
        if output.exists() and any(output.iterdir()):
            print(f"[{architecture}] exists at {output} — skipping")
            summary[architecture] = {"status": "EXISTS", "output": str(output)}
            continue
        print(f"[{architecture}] training ({args.epochs} epoch(s))…", flush=True)
        report = train(
            SimpleNamespace(
                manifest=args.manifest,
                root=args.root,
                output=output,
                profile=args.profile,
                architecture=architecture,
                initial_weights=None,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                threads=args.threads,
            )
        )
        summary[architecture] = {
            "status": report["status"],
            "output": str(output),
            "onnx_max_probability_error": report["onnx_max_probability_error"],
            "test": report["test"],
            "commercial_release_approved": False,
        }
        print(
            f"[{architecture}] done, parity={report['onnx_max_probability_error']:.2e}",
            flush=True,
        )

    summary_path = args.output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"summary": str(summary_path), "architectures": list(summary)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
