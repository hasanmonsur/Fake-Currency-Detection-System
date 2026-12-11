"""Scaffold a dataset manifest from a folder of currency images.

Walks ``--root`` recursively and emits a schema-valid manifest skeleton:
authenticity follows a ``genuine/`` / ``counterfeit/`` / ``unknown/`` folder
convention, side/channel follow filename tokens, and files named
``<physical_note_id>__<view>.jpg`` share one physical-note id (multiple views
of one note must never leak across splits). Splits come from an explicit
``train/ calibration/ validation/ test/`` folder when present, otherwise from
the deterministic grouped split in ``banknoteai.ml.dataset``.

This tool only inventories bytes and hashes. It does not verify rights,
labels, or authenticity — fill ``label_reference``/``label_reviewer`` per
sample and the source authorization fields after independent human review,
then run the dataset audit before any training.

Usage (from repository root)::

    python tools/scaffold_bd_dataset.py \
        --root path/to/captures --out path/to/manifest.json \
        --dataset-id BDT-100-2023-V1 --profile-key BDT:100:2023 \
        --source-id bb-lab --owner "Authorized laboratory (replace)" \
        --license-name "Custody agreement (replace)" \
        --license-reference "agreement-ref (replace)" \
        --device-id rig-01 --calibration-id cal-2026-01 \
        --acquisition-id batch-001 --group-seed bd-100-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))

from banknoteai.domain.enums import CaptureChannel
from banknoteai.ml.dataset import DatasetManifest, grouped_split

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
AUTHENTICITY_FOLDERS = {"genuine", "counterfeit", "unknown", "non_note"}
SPLIT_FOLDERS = {"train", "calibration", "validation", "test"}
CHANNEL_TOKENS = [
    ("transmitted", CaptureChannel.TRANSMITTED),
    ("magnetic", CaptureChannel.MAGNETIC),
    ("thickness", CaptureChannel.THICKNESS),
    ("infrared", CaptureChannel.INFRARED),
    ("_ir", CaptureChannel.INFRARED),
    ("uv", CaptureChannel.UV),
    ("rgb_back", CaptureChannel.RGB_BACK),
    ("_back", CaptureChannel.RGB_BACK),
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan(root: Path, args) -> dict:
    samples = []
    images = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    for index, path in enumerate(images, start=1):
        relative = path.relative_to(root).as_posix()
        parts = [part.lower() for part in path.relative_to(root).parts]
        folders = parts[:-1]
        stem = path.stem
        note_id = stem.split("__")[0]
        authenticity = next(
            (f for f in folders if f in AUTHENTICITY_FOLDERS), "unknown"
        )
        split_folder = next((f for f in folders if f in SPLIT_FOLDERS), None)
        split = split_folder or grouped_split(note_id, seed=args.group_seed)
        haystack = f"/{'/'.join(parts)}"
        channel = next(
            (
                token_channel
                for token, token_channel in CHANNEL_TOKENS
                if token in haystack
            ),
            CaptureChannel.RGB_FRONT,
        )
        side = (
            "back"
            if channel is CaptureChannel.RGB_BACK or "_back" in haystack
            else "front"
        )
        samples.append(
            {
                "id": f"sample-{index:04d}",
                "physical_note_id": note_id,
                "source_id": args.source_id,
                "profile_key": args.profile_key,
                "side": side,
                "channel": str(channel),
                "file_path": relative,
                "sha256": _sha256(path),
                "authenticity": authenticity,
                "label_reference": None,
                "label_reviewer": None,
                "split": split,
                "acquisition_id": args.acquisition_id,
                "device_id": args.device_id,
                "calibration_id": args.calibration_id,
                "derived_from": None,
            }
        )
    manifest = {
        "schema_version": 1,
        "dataset_id": args.dataset_id,
        "version": args.version,
        "sources": [
            {
                "id": args.source_id,
                "owner": args.owner,
                "license_name": args.license_name,
                "license_reference": args.license_reference,
                "commercial_use_authorized": args.commercial_authorized,
                "authorization_reference": args.authorization_reference,
            }
        ],
        "samples": samples,
    }
    DatasetManifest.model_validate(manifest)  # fail loudly on a malformed skeleton
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--version", default="1")
    parser.add_argument(
        "--profile-key",
        required=True,
        help="e.g. BDT:100:2023 (must match the approved profile)",
    )
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--license-name", required=True)
    parser.add_argument("--license-reference", required=True)
    parser.add_argument("--authorization-reference", default=None)
    parser.add_argument("--commercial-authorized", action="store_true")
    parser.add_argument("--device-id", required=True)
    parser.add_argument("--calibration-id", required=True)
    parser.add_argument("--acquisition-id", required=True)
    parser.add_argument("--group-seed", default="bd-v1")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.root.is_dir():
        raise SystemExit(f"dataset root not found: {args.root}")
    if args.out.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite {args.out} (pass --force)")

    manifest = scan(args.root, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    unknowns = sum(1 for s in manifest["samples"] if s["authenticity"] == "unknown")
    print(
        json.dumps(
            {
                "manifest": str(args.out),
                "samples": len(manifest["samples"]),
                "physical_notes": len(
                    {s["physical_note_id"] for s in manifest["samples"]}
                ),
                "unknown_authenticity": unknowns,
                "next_steps": [
                    "Fill label_reference + label_reviewer for every genuine/counterfeit sample after independent review",
                    "Confirm source authorization fields (owner/license/reference) reflect real custody documents",
                    "Audit: run audit_dataset via python -c (see BANGLADESH_TRAINING_GUIDE.md) and fix all errors",
                    "Only then train (tools/train_all_screening_models.py / train_anomaly.py / train_padim.py)",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
