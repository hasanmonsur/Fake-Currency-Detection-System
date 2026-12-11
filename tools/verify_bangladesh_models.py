"""Run every registered model bundle against the bundled taka fixtures.

Engineering verification only: the fixtures are unlabeled regression images
without reviewed provenance, and every registered bundle currently carries
synthetic-smoke weights. This script proves each model *loads and infers* on
Bangladesh taka images and records the raw outputs; it cannot and does not
establish fake-note detection performance for BDT.

Usage (from repository root, backend importable)::

    python tools/verify_bangladesh_models.py
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))

from banknoteai.config import get_settings  # noqa: E402
from banknoteai.vision.anomaly import PaDiMRuntime, PatchCoreRuntime  # noqa: E402
from banknoteai.vision.onnx import OnnxRuntime  # noqa: E402

FIXTURE_DIR = PROJECT / "backend" / "tests" / "fixtures" / "taka"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def fixture_files() -> list[Path]:
    return sorted(p for p in FIXTURE_DIR.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def registered_models(db_path: Path) -> list[dict]:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT name, version, kind, status, storage_key, manifest FROM model_versions ORDER BY kind, name"
    ).fetchall()
    connection.close()
    return [dict(row) for row in rows]


def main() -> int:
    settings = get_settings()
    db_path = PROJECT / "backend" / "data" / "banknoteai.db"
    models_root = settings.models_dir
    fixtures = fixture_files()
    if not fixtures:
        print(f"no taka fixtures under {FIXTURE_DIR}", file=sys.stderr)
        return 2

    images = {}
    fixture_meta = []
    for path in fixtures:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        images[path.name] = image
        fixture_meta.append(
            {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
            }
        )

    results: dict[str, dict] = {}
    all_loaded = True
    all_finite = True
    for record in registered_models(db_path):
        manifest = json.loads(record["manifest"])
        bundle_path = Path(models_root) / record["storage_key"]
        entry: dict = {
            "kind": record["kind"],
            "version": record["version"],
            "status": record["status"],
            "runtime_model_type": manifest.get("runtime", {}).get("model_type", "onnx"),
            "per_fixture": {},
        }
        try:
            model_type = entry["runtime_model_type"]
            if model_type == "patchcore":
                runtime = PatchCoreRuntime(bundle_path, manifest)
                for name, image in images.items():
                    score = runtime.score(image)
                    entry["per_fixture"][name] = {"anomaly_score": score}
                    all_finite = all_finite and 0.0 <= score <= 1.0
            elif model_type == "padim":
                runtime = PaDiMRuntime(bundle_path, manifest)
                for name, image in images.items():
                    score = runtime.score(image)
                    entry["per_fixture"][name] = {"anomaly_score": score}
                    all_finite = all_finite and 0.0 <= score <= 1.0
            else:
                runtime = OnnxRuntime(bundle_path, manifest)
                for name, image in images.items():
                    probabilities = runtime.classify(image)
                    top_label = max(probabilities, key=probabilities.get)
                    entry["per_fixture"][name] = {
                        "top_label": top_label,
                        "top_probability": probabilities[top_label],
                        "probabilities": probabilities,
                    }
                    all_finite = all_finite and all(0.0 <= v <= 1.0 for v in probabilities.values())
        except Exception as exc:  # noqa: BLE001 - per-model isolation is the point of the report
            all_loaded = False
            entry["load_error"] = f"{type(exc).__name__}: {exc}"
        results[record["name"]] = entry

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": "Engineering load/inference verification on unlabeled taka fixtures; NOT a detection validation",
        "fixtures": fixture_meta,
        "models": results,
        "checks": {
            "all_registered_models_loaded": all_loaded,
            "all_outputs_finite_and_bounded": all_finite,
            "models_evaluated": len(results),
        },
        "bdt_decision_today": (
            "UNSUPPORTED — no approved BDT currency profile exists in the registry "
            "(PLAN Phase 2 gate: authorized specimens and signed-off feature specification). "
            "Submitting taka images under any profile key returns UNSUPPORTED or non-PASS "
            "escalations by design; no BDT authenticity claim is made."
        ),
        "limitations": [
            "All registered bundles carry synthetic-smoke weights (trained on generated patterns/noise), not banknote training",
            "Taka fixtures are unlabeled regression images without reviewed provenance or authenticity labels",
            "Classifier label sets are counterfeit/genuine (synthetic), not BDT denominations or designs",
            "No BDT profile, sensor channel, or independent test set exists yet (PLAN Phases 2-5)",
            "Anomaly scores are uncalibrated for taka imagery and remain INCONCLUSIVE evidence by policy",
        ],
        "commercial_release_approved": False,
    }
    out = PROJECT / "reports" / "BD_MODELS_SMOKE.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"checks": report["checks"], "report": str(out)}, indent=2))
    for name, entry in results.items():
        first = next(iter(entry["per_fixture"].values()), {})
        print(f"{name:<45} {entry['kind']:<10} {entry['status']:<10} first-fixture: {first}")
    return 0 if all_loaded and all_finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
