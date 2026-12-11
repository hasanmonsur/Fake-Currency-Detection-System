"""Metadata/integrity fixtures only; no banknotes, training data or accuracy claims."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from banknoteai.ml.dataset import DatasetManifest, audit_dataset, grouped_split


@pytest.fixture
def manifest(tmp_path):
    samples = []
    for number, partition in enumerate(("train", "calibration", "validation", "test")):
        # Arbitrary bytes test file integrity, not image quality or authenticity.
        data = f"unit-test-content-{number}".encode()
        filename = f"fixture-{number}.dat"
        (tmp_path / filename).write_bytes(data)
        samples.append(
            {
                "id": f"sample-{number}",
                "physical_note_id": f"UNIT-ONLY-{number}",
                "source_id": "unit-source",
                "profile_key": "TEST:1:FIXTURE",
                "side": "front",
                "channel": "RGB_FRONT",
                "file_path": filename,
                "sha256": hashlib.sha256(data).hexdigest(),
                "authenticity": "genuine",
                "label_reference": "UNIT-LABEL-NOT-A-REAL-NOTE",
                "label_reviewer": "unit-fixture-reviewer",
                "split": partition,
                "acquisition_id": f"unit-acq-{number}",
                "device_id": "unit-device",
                "calibration_id": "unit-calibration",
            }
        )
    return DatasetManifest.model_validate(
        {
            "dataset_id": "UNIT-TEST-NOT-A-DATASET",
            "version": "1",
            "sources": [
                {
                    "id": "unit-source",
                    "owner": "Unit fixture",
                    "license_name": "TEST-ONLY",
                    "license_reference": "unit-reference",
                    "commercial_use_authorized": True,
                    "authorization_reference": "TEST-DECLARATION-NOT-LEGAL-AUTHORIZATION",
                }
            ],
            "samples": samples,
        }
    )


def test_metadata_checks_do_not_assert_commercial_approval(manifest, tmp_path):
    report = audit_dataset(manifest, tmp_path)
    assert report["integrity_ok"] and report["training_metadata_checks_passed"]
    assert report["commercial_release_approved"] is False
    assert report["physical_notes"] == 4
    assert "Independent rights/label review" in report["limitation"]


def test_views_of_same_physical_note_cannot_cross_partitions(manifest, tmp_path):
    manifest.samples[1].physical_note_id = manifest.samples[0].physical_note_id
    report = audit_dataset(manifest, tmp_path)
    assert not report["integrity_ok"]
    assert any("physical note" in e and "leakage" in e for e in report["errors"])


def test_identical_bytes_cannot_leak_under_different_note_ids(manifest, tmp_path):
    manifest.samples[1].file_path = manifest.samples[0].file_path
    manifest.samples[1].sha256 = manifest.samples[0].sha256
    report = audit_dataset(manifest, tmp_path)
    assert any("duplicate bytes across partitions" in e for e in report["errors"])


def test_conflicting_note_labels_are_rejected(manifest, tmp_path):
    manifest.samples[1].physical_note_id = manifest.samples[0].physical_note_id
    manifest.samples[1].split = "train"
    manifest.samples[1].authenticity = "counterfeit"
    assert any(
        "conflicting profile/authenticity" in e for e in audit_dataset(manifest, tmp_path)["errors"]
    )


@pytest.mark.parametrize("unsafe", ["../outside.dat", "/outside.dat", "C:\\outside.dat"])
def test_dataset_paths_are_confined(manifest, tmp_path, unsafe):
    manifest.samples[0].file_path = unsafe
    report = audit_dataset(manifest, tmp_path)
    assert any("unsafe dataset path" in e for e in report["errors"])


def test_checksum_mismatch_blocks_training_metadata_gate(manifest, tmp_path):
    (tmp_path / manifest.samples[0].file_path).write_bytes(b"changed")
    report = audit_dataset(manifest, tmp_path)
    assert not report["training_metadata_checks_passed"]
    assert any("checksum mismatch" in e for e in report["errors"])


def test_unapproved_rights_and_unknown_labels_remain_ineligible(manifest, tmp_path):
    manifest.sources[0].commercial_use_authorized = False
    manifest.samples[0].authenticity = "unknown"
    report = audit_dataset(manifest, tmp_path)
    assert report["integrity_ok"] and not report["training_metadata_checks_passed"]
    assert len(report["eligibility_issues"]) == 2


def test_known_labels_need_adjudication_metadata(manifest, tmp_path):
    manifest.samples[0].label_reference = None
    report = audit_dataset(manifest, tmp_path)
    assert report["integrity_ok"] and not report["training_metadata_checks_passed"]
    assert any(
        "adjudication reference/reviewer missing" in issue for issue in report["eligibility_issues"]
    )


@pytest.mark.parametrize("parent", ["sample-1", "sample-0", "missing"])
def test_derivative_lineage_cannot_cross_groups_cycle_or_disappear(manifest, tmp_path, parent):
    manifest.samples[0].derived_from = parent
    report = audit_dataset(manifest, tmp_path)
    assert not report["integrity_ok"]
    assert any("derivative" in e for e in report["errors"])


def test_duplicate_ids_and_unknown_source_are_rejected(manifest, tmp_path):
    manifest.samples[1].id = manifest.samples[0].id
    manifest.samples[2].source_id = "missing"
    report = audit_dataset(manifest, tmp_path)
    assert "duplicate sample IDs" in report["errors"]
    assert any("unknown source" in e for e in report["errors"])


def test_split_allocation_uses_note_identity_not_image_order():
    forward = {str(n): grouped_split(str(n), seed="locked-test-seed") for n in range(200)}
    backward = {
        str(n): grouped_split(str(n), seed="locked-test-seed") for n in reversed(range(200))
    }
    assert forward == backward
    assert set(forward.values()) == {"train", "calibration", "validation", "test"}


def test_contract_requires_nonempty_ids_and_valid_hashes(manifest):
    payload = manifest.model_dump()
    payload["samples"][0]["physical_note_id"] = " "
    payload["samples"][0]["sha256"] = "not-a-digest"
    with pytest.raises(ValidationError):
        DatasetManifest.model_validate(payload)


def test_dataset_audit_cli_writes_metadata_report(manifest, tmp_path):
    project = Path(__file__).resolve().parents[2]
    document = tmp_path / "manifest.json"
    document.write_text(manifest.model_dump_json(), encoding="utf-8")
    output = tmp_path / "audit.json"
    result = subprocess.run(
        [
            sys.executable,
            str(project / "tools/audit_dataset.py"),
            str(document),
            "--dataset-root",
            str(tmp_path),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report["training_metadata_checks_passed"] and not report["commercial_release_approved"]


def test_dataset_audit_cli_rejects_incomplete_manifest(tmp_path):
    project = Path(__file__).resolve().parents[2]
    document = tmp_path / "incomplete.json"
    document.write_text('{"schema_version":1}', encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(project / "tools/audit_dataset.py"),
            str(document),
            "--dataset-root",
            str(tmp_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert not json.loads(result.stdout)["training_metadata_checks_passed"]
