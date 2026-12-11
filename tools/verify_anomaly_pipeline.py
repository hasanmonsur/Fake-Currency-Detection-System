"""Exercise PatchCore bundle building with synthetic patterns. NO banknotes.

Run with the isolated ML Python environment from the repository root.
Artifacts stay under ignored .local/anomaly-smoke; only engineering facts are reported.
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))
from banknoteai.ml.train_anomaly import build  # noqa: E402
from banknoteai.vision.anomaly import PatchCoreRuntime  # noqa: E402


def genuine_pattern(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.tile(np.linspace(40, 200, 180, dtype=np.uint8), (80, 1))
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for _ in range(4):
        center = (int(rng.integers(20, 160)), int(rng.integers(15, 65)))
        cv2.circle(image, center, int(rng.integers(6, 18)), (255, 255, 255), 2)
    return image


def main():
    root = PROJECT / ".local" / "anomaly-smoke"
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    samples = []

    def add(split, authenticity, index, image):
        name = f"{split}-{authenticity}-{index}.png"
        path = root / name
        cv2.imwrite(str(path), image)
        authenticity_label = authenticity
        samples.append(
            {
                "id": name,
                "physical_note_id": f"SYNTHETIC-NO-NOTE-{name}",
                "source_id": "synthetic",
                "profile_key": "TEST:1:NO-NOTES",
                "side": "front",
                "channel": "RGB_FRONT",
                "file_path": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "authenticity": authenticity_label,
                "split": split,
                "label_reference": "ARBITRARY-UNIT-LABEL-NOT-A-NOTE",
                "label_reviewer": "TEST-FIXTURE",
                "acquisition_id": name,
                "device_id": "SYNTHETIC",
                "calibration_id": "SYNTHETIC",
            }
        )

    for index in range(3):
        add("train", "genuine", index, genuine_pattern(100 + index))
    for index in range(2):
        add("calibration", "genuine", index, genuine_pattern(200 + index))
    for index in range(2):
        add("calibration", "counterfeit", index, rng.integers(0, 256, (80, 180, 3), dtype=np.uint8))
    for index in range(2):
        add("validation", "genuine", index, genuine_pattern(300 + index))
        add("validation", "counterfeit", index, rng.integers(0, 256, (80, 180, 3), dtype=np.uint8))
    for index in range(2):
        add("test", "genuine", index, genuine_pattern(400 + index))
        add("test", "counterfeit", index, rng.integers(0, 256, (80, 180, 3), dtype=np.uint8))

    manifest = {
        "dataset_id": "SYNTHETIC-ENGINEERING-SMOKE-NO-BANKNOTES",
        "version": "1",
        "sources": [
            {
                "id": "synthetic",
                "owner": "unit fixture",
                "license_name": "TEST-ONLY",
                "license_reference": "generated patterns",
                "commercial_use_authorized": True,
                "authorization_reference": "TEST-DECLARATION-NOT-AUTHORIZATION",
            }
        ],
        "samples": samples,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    report = build(
        SimpleNamespace(
            manifest=manifest_path,
            root=root,
            output=output,
            profile="TEST:1:NO-NOTES",
            architecture="mobilenet_v3_large",
            initial_weights=None,
            coreset_size=200,
            seed=42,
            threads=4,
        )
    )

    bundle_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    runtime = PatchCoreRuntime(output / "patchcore_bundle.zip", bundle_manifest)
    genuine_scores = [
        runtime.score(cv2.imread(str(root / f"calibration-genuine-{i}.png")))
        for i in range(2)
    ]
    counterfeit_scores = [
        runtime.score(cv2.imread(str(root / f"calibration-counterfeit-{i}.png")))
        for i in range(2)
    ]
    assert all(0.0 <= score <= 1.0 for score in genuine_scores + counterfeit_scores)

    result = {
        "status": "PASSED",
        "scope": "synthetic engineering smoke only",
        "real_banknotes_used": 0,
        "bundle_built": True,
        "coreset_size": report["coreset_size"],
        "onnx_max_feature_error": report["onnx_max_feature_error"],
        "genuine_calibration_scores": genuine_scores,
        "counterfeit_scores_report_only": counterfeit_scores,
        "commercial_release_approved": False,
        "accuracy_claim": "None: random-init backbone and synthetic patterns cannot validate anomaly detection",
    }
    report_path = PROJECT / "reports" / "ANOMALY_PIPELINE_SMOKE.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
