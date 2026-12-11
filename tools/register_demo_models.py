"""Register trained screening bundles as signed demo models (maker-checker).

For every architecture directory under ``--root`` containing ``manifest.json``
and ``screening.onnx`` (as produced by ``tools/train_all_screening_models.py``),
this builds a registry manifest (kind=classifier, bound to ``--profile-key``),
signs it with the demo Ed25519 key, registers it with the maker account, and
approves each activation as the distinct checker account. ``--activate``
selects which architecture ends up ACTIVE (approved last); the others remain
REGISTERED/SUPERSEDED and visible in the portal Models page.

Demo weights only: bundles produced from synthetic fixtures demonstrate the
deployment path and make no detection claims.

Usage (from repository root, backend installed or PYTHONPATH=backend/src)::

    python tools/register_demo_models.py \
        --root .local/all-models \
        --signing-private .local/signing-private.pem \
        --signing-public .local/signing-public.pem \
        --maker admin --checker admin2 --activate efficientnet_b3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend" / "src"))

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
from banknoteai.infrastructure.security.crypto import sha256_hex, sign_bytes
from banknoteai.infrastructure.storage.evidence import ModelBundleStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--signing-private", type=Path, required=True)
    parser.add_argument("--signing-public", type=Path, required=True)
    parser.add_argument("--maker", default="admin")
    parser.add_argument("--checker", default="admin2")
    parser.add_argument("--activate", default="efficientnet_b3")
    parser.add_argument("--profile-key", default="INR:500:2016")
    args = parser.parse_args()

    settings = get_settings()
    factory = create_session_factory(create_engine_from_settings(settings))
    uow_factory = lambda: SqlUnitOfWork(factory)
    with uow_factory() as uow:
        maker = uow.users.by_username(args.maker)
        checker = uow.users.by_username(args.checker)
    if maker is None or checker is None:
        raise SystemExit(
            f"maker/checker account missing (maker={args.maker}, checker={args.checker})"
        )
    if maker.id == checker.id:
        raise SystemExit("maker and checker must be distinct accounts")

    private_pem = args.signing_private.read_bytes()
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

    arch_dirs = sorted(
        p
        for p in args.root.iterdir()
        if p.is_dir() and (p / "screening.onnx").is_file()
    )
    if not arch_dirs:
        raise SystemExit(f"no trained bundles found under {args.root}")
    # Activate the requested architecture last so it ends up ACTIVE.
    arch_dirs.sort(key=lambda p: (p.name == args.activate, p.name))

    registered = []
    for directory in arch_dirs:
        export = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        artifact = (directory / "screening.onnx").read_bytes()
        manifest = {
            "name": export["name"],
            "version": "demo1",
            "kind": "classifier",
            "training_status": "EXPERIMENTAL",
            "commercial_release_approved": False,
            "artifact_sha256": sha256_hex(artifact),
            "profile_key": args.profile_key,
            "runtime": export["runtime"],
            "demo_note": "Synthetic-smoke weights; deployment-path demo only (tools/train_all_screening_models.py).",
        }
        signature = sign_bytes(private_pem, canonical_manifest_bytes(manifest))
        try:
            model, approval = service.register(
                actor=maker,
                manifest_bytes=json.dumps(manifest).encode(),
                signature=signature,
                artifact=artifact,
                filename="screening.onnx",
            )
        except PolicyViolation as exc:
            print(f"[{directory.name}] already registered — skipping ({exc})")
            continue
        approvals.decide(
            approval_id=approval.id,
            checker=checker,
            approve=True,
            comment=f"Demo activation of {directory.name} (synthetic smoke weights)",
        )
        registered.append((directory.name, model.name, model.version))
        print(
            f"[{directory.name}] registered + approved -> {model.name} {model.version}"
        )

    active = service.active("classifier")
    print(
        json.dumps(
            {
                "registered_now": registered,
                "active_classifier": f"{active.name}@{active.version}"
                if active
                else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
