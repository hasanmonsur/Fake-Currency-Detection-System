"""Import reference sub-feature templates from an authorised specimen source.

This tool never downloads anything. It copies images that the operator has already
confirmed they are legally allowed to use, records their SHA-256 digests in a
bundle manifest, and lays them out in the layout expected by
``FileSystemTemplateRepository``.

Usage (from the repository root)::

    python tools/import_reference_dataset.py \
        --source "<path-to>/Fake-Currency-Detection-System/Project_files/Dataset" \
        --dest backend/data/templates \
        --authorised

Without ``--authorised`` the tool refuses to run: distributing or training on
currency images without authorisation is out of scope for this project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

#: (denomination, template bundle, source feature directory name)
BUNDLES = [
    (500, "inr_500_2016", "500_Features Dataset"),
    (2000, "inr_2000_2016", "2000_Features Dataset"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_bundle(source: Path, dest_root: Path, denomination: int, bundle: str, folder: str) -> dict:
    feature_root = source / folder
    if not feature_root.is_dir():
        raise SystemExit(f"source feature directory not found: {feature_root}")

    target = dest_root / bundle
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    features: dict[str, list[dict]] = {}
    for feature_dir in sorted(feature_root.iterdir()):
        if not feature_dir.is_dir():
            continue
        # "Feature 3" -> "reference.feature_3"
        suffix = feature_dir.name.split()[-1]
        feature_id = f"reference.feature_{suffix}"
        out_dir = target / feature_id
        out_dir.mkdir()
        files = []
        for index, image in enumerate(
            sorted(p for p in feature_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), start=1
        ):
            destination = out_dir / f"{index:02d}{image.suffix.lower()}"
            shutil.copy2(image, destination)
            files.append(
                {
                    "file": destination.name,
                    "bytes": destination.stat().st_size,
                    "sha256": sha256(destination),
                }
            )
        if files:
            features[feature_id] = files

    manifest = {
        "schema_version": 1,
        "bundle": bundle,
        "denomination": denomination,
        "source": "authorised reference corpus (metadata only; images not redistributed with code)",
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "feature_count": len(features),
        "features": features,
        "authorisation_acknowledged": True,
    }
    with (target / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Dataset directory of the reference corpus")
    parser.add_argument("--dest", default=Path("backend/data/templates"), type=Path)
    parser.add_argument(
        "--authorised",
        action="store_true",
        help="confirm you are legally authorised to use these specimens for this purpose",
    )
    args = parser.parse_args(argv)

    if not args.authorised:
        print(
            "refusing to import: pass --authorised only after confirming you hold the rights to "
            "use these currency images for automated authentication research",
            file=sys.stderr,
        )
        return 2
    if not args.source.is_dir():
        print(f"source not found: {args.source}", file=sys.stderr)
        return 2

    args.dest.mkdir(parents=True, exist_ok=True)
    for denomination, bundle, folder in BUNDLES:
        manifest = build_bundle(args.source, args.dest, denomination, bundle, folder)
        print(
            f"imported {manifest['feature_count']} feature templates for INR {denomination} "
            f"-> {args.dest / bundle}"
        )
    print("done. Template bundles are excluded from version control by .gitignore.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
