"""Register and (optionally) activate one trained authenticity bundle.

Reads a bundle directory produced by ``tools/train_bdt_authenticity.py``
(``screening.onnx`` + ``manifest.json`` + ``report.json``), builds a registry
manifest of ``kind = "authenticity"`` that carries the *measured* held-out
metrics and the dataset provenance, signs it with the pinned Ed25519 key,
registers it as the maker, and — with ``--approve`` — activates it as a
distinct checker account.

Deliberately refuses to invent numbers: every metric in the manifest comes
from ``report.json``. If a measurement is missing the field is omitted rather
than defaulted, and the manifest is always stamped
``commercial_release_approved: false``.

Usage (from repository root, backend importable)::

    python tools/register_bdt_authenticity.py \
        --bundle .local/bdt-auth-out \
        --signing-private .local/signing-private.pem \
        --signing-public .local/signing-public.pem \
        --maker admin --checker admin2 --profile-key BDT:500:2023 --approve
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))


def _accuracy(block: dict | None) -> float | None:
    if not isinstance(block, dict):
        return None
    value = block.get("accuracy")
    return float(value) if isinstance(value, (int, float)) else None


def build_manifest(bundle: Path, *, version: str, profile_key: str) -> dict:
    from banknoteai.infrastructure.security.crypto import sha256_hex

    export = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    report_path = bundle / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    artifact = (bundle / "screening.onnx").read_bytes()
    runtime = dict(export["runtime"])
    if runtime.get("task") != "authenticity":
        raise SystemExit(f"bundle runtime.task is {runtime.get('task')!r}, expected 'authenticity'")
    if list(runtime.get("labels", [])) != ["genuine", "counterfeit"]:
        raise SystemExit("bundle labels must be exactly ['genuine', 'counterfeit']")

    denominations = [int(value) for value in runtime.get("denominations", [])]
    if not denominations:
        raise SystemExit(
            "bundle runtime.denominations is missing; the runtime would score every "
            "denomination, which this dataset does not support"
        )
    try:
        profile_denomination = int(str(profile_key).split(":")[1])
    except (IndexError, ValueError) as exc:
        raise SystemExit(f"profile key {profile_key!r} is not CODE:DENOM:SERIES") from exc
    if profile_denomination not in denominations:
        raise SystemExit(
            f"profile {profile_key} is {profile_denomination} taka but the bundle only "
            f"covers {denominations}"
        )

    thresholds = report.get("validation_thresholds") or {}
    metrics: dict[str, float] = {}
    for name, value in (
        ("heldout_note_accuracy_raw", _accuracy(report.get("test_note_raw"))),
        ("heldout_note_accuracy_dedup", _accuracy(report.get("test_note_dedup"))),
        ("validation_note_accuracy", _accuracy(report.get("validation_note_raw"))),
        ("onnx_parity_max_abs_diff", report.get("onnx_parity_max_abs_diff")),
    ):
        if isinstance(value, (int, float)):
            metrics[name] = float(value)
    for name in ("counterfeit_threshold", "genuine_threshold"):
        if isinstance(thresholds.get(name), (int, float)):
            metrics[f"profile_{name}"] = float(thresholds[name])

    dataset = report.get("dataset") or {}
    return {
        "name": str(export["name"]),
        "version": version,
        "kind": "authenticity",
        "training_status": "EXPERIMENTAL",
        "screening_only": True,
        "commercial_release_approved": False,
        "artifact_sha256": sha256_hex(artifact),
        "profile_key": profile_key,
        "denominations": denominations,
        "runtime": runtime,
        "metrics": metrics,
        "dataset": {
            key: dataset.get(key)
            for key in ("source", "doi", "license", "notes", "images", "views_per_note")
            if dataset.get(key) is not None
        },
        "evaluation": {
            "protocol": "note-folder grouped 70/15/15 split with cross-split near-duplicate audit",
            "heldout_notes": (report.get("test_note_raw") or {}).get("count"),
            "heldout_notes_after_dedup": (report.get("test_note_dedup") or {}).get("count"),
            "leakage_audit": (dataset.get("leakage_audit") or {}).get("test"),
        },
        "limitations": report.get("limitations")
        or [
            "500/1000 BDT only; single counterfeit source; RGB smartphone views only.",
            "Research screening signal, never a commercial authentication claim.",
        ],
    }


def main() -> int:
    from banknoteai.application.approvals import ApprovalService
    from banknoteai.application.models import ModelService, canonical_manifest_bytes
    from banknoteai.application.registry import RegistryService
    from banknoteai.config import get_settings
    from banknoteai.domain.errors import PolicyViolation
    from banknoteai.infrastructure.db.session import (
        create_engine_from_settings,
        create_session_factory,
    )
    from banknoteai.infrastructure.db.uow import SqlUnitOfWork
    from banknoteai.infrastructure.registry_provider import DbProfileProvider
    from banknoteai.infrastructure.security.crypto import sign_bytes
    from banknoteai.infrastructure.storage.evidence import ModelBundleStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--profile-key", default="BDT:500:2023")
    parser.add_argument("--signing-private", type=Path, required=True)
    parser.add_argument("--signing-public", type=Path, required=True)
    parser.add_argument("--maker", default="admin")
    parser.add_argument("--checker", default="admin2")
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args()

    manifest = build_manifest(args.bundle, version=args.version, profile_key=args.profile_key)
    print(json.dumps(manifest, indent=2))
    if not manifest["metrics"]:
        raise SystemExit("report.json carries no measured metrics; refusing to register")

    settings = get_settings()
    factory = create_session_factory(create_engine_from_settings(settings))

    def uow_factory():
        return SqlUnitOfWork(factory)

    with uow_factory() as uow:
        maker = uow.users.by_username(args.maker)
        checker = uow.users.by_username(args.checker)
        profiles = {record.key for record in uow.profiles.all()}
    if maker is None or checker is None:
        raise SystemExit(f"maker/checker account missing ({args.maker}/{args.checker})")
    if maker.id == checker.id:
        raise SystemExit("maker and checker must be distinct accounts")
    if args.profile_key not in profiles:
        raise SystemExit(f"profile {args.profile_key} is not in the approved registry")

    service = ModelService(
        uow_factory,
        ModelBundleStore(settings.models_dir),
        pinned_public_keys=[str(args.signing_public.resolve())],
    )
    approvals = ApprovalService(
        uow_factory,
        registry_service=RegistryService(
            uow_factory, DbProfileProvider(factory, settings.registry_dir)
        ),
        model_service=service,
    )

    signature = sign_bytes(args.signing_private.read_bytes(), canonical_manifest_bytes(manifest))
    try:
        model, approval = service.register(
            actor=maker,
            manifest_bytes=json.dumps(manifest).encode(),
            signature=signature,
            artifact=(args.bundle / "screening.onnx").read_bytes(),
            filename="screening.onnx",
        )
    except PolicyViolation as exc:
        print(f"already registered: {exc}")
        active = service.active("authenticity")
        print(f"active authenticity model: {active.name}@{active.version}" if active else "none")
        return 1

    print(f"registered {model.name}@{model.version} kind={model.kind} status={model.status}")
    if not args.approve:
        print(f"approval pending: {approval.id} (approve as {args.checker} in the portal)")
        return 0

    approvals.decide(
        approval_id=approval.id,
        checker=checker,
        approve=True,
        comment=(
            f"Activate {model.name}@{model.version} on {args.profile_key}: JaalTaka "
            f"held-out note accuracy raw={manifest['metrics'].get('heldout_note_accuracy_raw')}, "
            f"dedup={manifest['metrics'].get('heldout_note_accuracy_dedup')}. "
            "Experimental screening evidence only."
        ),
    )
    active = service.active("authenticity")
    print(
        "activated: "
        + (f"{active.name}@{active.version}" if active else "none")
        + f" (profile {active.manifest.get('profile_key') if active else '?'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
