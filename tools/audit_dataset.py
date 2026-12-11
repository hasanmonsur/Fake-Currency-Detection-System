"""Validate a dataset manifest before it can enter a training workflow."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from banknoteai.ml.dataset import DatasetManifest, audit_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        manifest = DatasetManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
        result = audit_dataset(manifest, args.dataset_root)
    except (ValidationError, OSError, ValueError) as exc:
        result = {
            "integrity_ok": False,
            "training_metadata_checks_passed": False,
            "commercial_release_approved": False,
            "errors": [str(exc)],
        }
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if result["training_metadata_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
