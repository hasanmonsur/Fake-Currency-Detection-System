"""Physical-note dataset contracts and fail-closed metadata/integrity checks.

Passing these checks does not establish specimen authority, label truth, sample
adequacy, commercial rights or achieved model performance. Those require review.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..domain.enums import CaptureChannel

Split = Literal["train", "calibration", "validation", "test", "quarantine"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DatasetSource(StrictModel):
    id: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    license_name: str = Field(min_length=1)
    license_reference: str = Field(min_length=1)
    commercial_use_authorized: bool = False
    authorization_reference: str | None = None


class NoteSample(StrictModel):
    id: str = Field(min_length=1)
    physical_note_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    profile_key: str = Field(min_length=1)
    side: Literal["front", "back"]
    channel: CaptureChannel
    file_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    authenticity: Literal["genuine", "counterfeit", "unknown", "non_note"]
    label_reference: str | None = None
    label_reviewer: str | None = None
    split: Split
    acquisition_id: str = Field(min_length=1)
    device_id: str = Field(min_length=1)
    calibration_id: str = Field(min_length=1)
    derived_from: str | None = None


class DatasetManifest(StrictModel):
    schema_version: Literal[1] = 1
    dataset_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    sources: list[DatasetSource] = Field(min_length=1)
    samples: list[NoteSample] = Field(min_length=1)


def grouped_split(physical_note_id: str, *, seed: str) -> Split:
    """Stable 70/10/10/10 grouping, independent of order or image/view count.

    This is a reproducible starting allocation, not a stratified sample-size or
    device/family holdout design. Never change seed after the test set is locked.
    """
    digest = hashlib.sha256(f"{seed}\0{physical_note_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return (
        "train"
        if bucket < 70
        else "calibration"
        if bucket < 80
        else "validation"
        if bucket < 90
        else "test"
    )


def _file_path(root: Path, relative: str) -> Path:
    value = PurePosixPath(relative.replace("\\", "/"))
    if value.is_absolute() or PureWindowsPath(relative).is_absolute() or ".." in value.parts:
        raise ValueError("dataset path must stay inside the dataset root")
    path = (root / Path(*value.parts)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("dataset path escapes the dataset root")
    return path


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit_dataset(manifest: DatasetManifest, root: Path) -> dict:
    errors: list[str] = []
    eligibility: list[str] = []
    sources = {source.id: source for source in manifest.sources}
    samples = {sample.id: sample for sample in manifest.samples}
    if len(sources) != len(manifest.sources):
        errors.append("duplicate source IDs")
    if len(samples) != len(manifest.samples):
        errors.append("duplicate sample IDs")
    for source in manifest.sources:
        if (
            not source.commercial_use_authorized
            or not (source.authorization_reference or "").strip()
        ):
            eligibility.append(
                f"source {source.id}: reviewed commercial authorization reference missing"
            )
    note_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    note_truth: dict[str, set[tuple[str, str]]] = defaultdict(set)
    hash_truth: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)
    for sample in manifest.samples:
        counts[sample.split] += 1
        note_splits[sample.physical_note_id].add(sample.split)
        hash_splits[sample.sha256].add(sample.split)
        note_truth[sample.physical_note_id].add((sample.profile_key, sample.authenticity))
        hash_truth[sample.sha256].add(sample.authenticity)
        if sample.source_id not in sources:
            errors.append(f"{sample.id}: unknown source")
        if sample.authenticity == "unknown" or sample.split == "quarantine":
            eligibility.append(f"{sample.id}: unknown label or quarantined sample")
        elif (
            not (sample.label_reference or "").strip() or not (sample.label_reviewer or "").strip()
        ):
            eligibility.append(f"{sample.id}: label adjudication reference/reviewer missing")
        try:
            path = _file_path(root, sample.file_path)
            if _digest(path) != sample.sha256:
                errors.append(f"{sample.id}: file checksum mismatch")
        except (ValueError, OSError):
            errors.append(f"{sample.id}: missing/unreadable file or unsafe dataset path")
        if sample.derived_from:
            parent = samples.get(sample.derived_from)
            if parent is None:
                errors.append(f"{sample.id}: derivative parent is absent")
            elif (
                parent.id == sample.id
                or parent.physical_note_id != sample.physical_note_id
                or parent.split != sample.split
            ):
                errors.append(
                    f"{sample.id}: derivative lineage crosses note/partition or references itself"
                )
            seen = {sample.id}
            ancestor = parent
            while ancestor is not None:
                if ancestor.id in seen:
                    errors.append(f"{sample.id}: cyclic derivative lineage")
                    break
                seen.add(ancestor.id)
                ancestor = samples.get(ancestor.derived_from) if ancestor.derived_from else None
    for key, partitions in note_splits.items():
        if len(partitions) > 1:
            errors.append(f"physical note {key}: partition leakage")
    for key, partitions in hash_splits.items():
        if len(partitions) > 1:
            errors.append(f"content {key}: duplicate bytes across partitions")
    if any(len(truths) > 1 for truths in note_truth.values()):
        errors.append("a physical note has conflicting profile/authenticity labels")
    if any(len(truths) > 1 for truths in hash_truth.values()):
        errors.append("identical content has conflicting authenticity labels")
    for partition in ("train", "calibration", "validation", "test"):
        if counts[partition] == 0:
            eligibility.append(f"{partition}: no samples")
    return {
        "dataset_id": manifest.dataset_id,
        "version": manifest.version,
        "integrity_ok": not errors,
        "training_metadata_checks_passed": not errors and not eligibility,
        "samples": len(manifest.samples),
        "physical_notes": len(note_splits),
        "partition_counts": dict(counts),
        "errors": sorted(set(errors)),
        "eligibility_issues": sorted(set(eligibility)),
        "commercial_release_approved": False,
        "limitation": "Metadata/integrity checks only. Independent rights/label review, sample adequacy, hardware and model validation remain required.",
    }
