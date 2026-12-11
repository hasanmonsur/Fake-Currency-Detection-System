"""Exercise training/export with random noise. NO banknotes or detection accuracy evidence.

Run with the isolated ML Python environment from the repository root.
Artifacts stay under ignored .local/ml-smoke; only engineering facts are reported.
"""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))
from banknoteai.ml.train_screening import train  # noqa: E402


def main():
    root = PROJECT / ".local" / "ml-smoke"
    root.mkdir(parents=True, exist_ok=True)
    samples = []
    rng = np.random.default_rng(42)
    for split in ("train", "calibration", "validation", "test"):
        for label in ("genuine", "counterfeit"):
            name = f"{split}-{label}.png"
            cv2.imwrite(str(root / name), rng.integers(0, 256, (80, 180, 3), dtype=np.uint8))
            samples.append({
                "id": name, "physical_note_id": f"SYNTHETIC-NO-NOTE-{name}",
                "source_id": "synthetic", "profile_key": "TEST:1:NO-NOTES",
                "side": "front", "channel": "RGB_FRONT", "file_path": name,
                "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
                "authenticity": label, "split": split,
                "label_reference": "ARBITRARY-UNIT-LABEL-NOT-A-NOTE",
                "label_reviewer": "TEST-FIXTURE", "acquisition_id": name,
                "device_id": "SYNTHETIC", "calibration_id": "SYNTHETIC",
            })
    manifest = {"dataset_id": "SYNTHETIC-ENGINEERING-SMOKE-NO-BANKNOTES", "version": "1",
                "sources": [{"id": "synthetic", "owner": "unit fixture",
                             "license_name": "TEST-ONLY", "license_reference": "generated noise",
                             "commercial_use_authorized": True,
                             "authorization_reference": "TEST-DECLARATION-NOT-AUTHORIZATION"}],
                "samples": samples}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    # Unique run directory avoids overwriting any model or previous experiment.
    import tempfile

    output = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    report = train(SimpleNamespace(manifest=path, root=root, output=output,
                                  profile="TEST:1:NO-NOTES", epochs=1, batch_size=2,
                                  seed=42, threads=4, initial_weights=None,
                                  architecture="mobilenet_v3_large"))
    result = {"status": "PASSED", "scope": "synthetic engineering smoke only",
              "real_banknotes_used": 0, "training_step_executed": True,
              "checkpoint_selection_executed": True, "temperature_selection_executed": True,
              "onnx_export_executed": True,
              "onnx_max_probability_error": report["onnx_max_probability_error"],
              "commercial_release_approved": False,
              "accuracy_claim": "None: random noise and arbitrary labels cannot validate detection"}
    (PROJECT / "reports" / "ML_PIPELINE_SMOKE.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
