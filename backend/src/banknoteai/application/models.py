"""Model registration, signature verification, activation and rollback."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..domain.errors import (
    ModelRejectedError,
    NotAuthorizedError,
    PolicyViolation,
)
from ..infrastructure.db.models import ApprovalRequest, ModelVersion
from ..infrastructure.security.crypto import (
    public_key_fingerprint,
    sha256_hex,
    verify_signature,
)
from ..infrastructure.storage.evidence import ModelBundleStore
from .ports import UnitOfWork

UowFactory = Callable[[], UnitOfWork]

logger = logging.getLogger(__name__)

REQUIRED_MANIFEST_FIELDS = ("name", "version", "kind")


def canonical_manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return json.dumps(
        {k: v for k, v in manifest.items() if k != "signature"},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


class ModelService:
    def __init__(
        self,
        uow_factory: UowFactory,
        bundle_store: ModelBundleStore,
        *,
        pinned_public_keys: Sequence[str],
        require_commercial_release: bool = False,
    ) -> None:
        self.uow_factory = uow_factory
        self.bundle_store = bundle_store
        self.pinned_public_keys = [self._materialise(key) for key in pinned_public_keys]
        self.require_commercial_release = require_commercial_release

    def verify_for_activation(self, model: ModelVersion) -> None:
        """Recheck trust and bytes at every activation, rollback and runtime load."""
        self._verify(model.manifest, model.signature)
        try:
            digest = sha256_hex(self.bundle_store.get(model.storage_key))
        except (OSError, ValueError) as exc:
            raise ModelRejectedError("model artifact is missing or inaccessible") from exc
        if digest != model.sha256 or digest != model.manifest.get("artifact_sha256"):
            raise ModelRejectedError("model artifact digest mismatch")
        if model.manifest.get("training_status") == "UNTRAINED":
            raise ModelRejectedError("untrained models cannot be activated")
        self._enforce_manifest_lifecycle(model.manifest)
        declared_profile = model.manifest.get("profile_key")
        if declared_profile and not self._manifest_profile_registered(str(declared_profile)):
            raise ModelRejectedError(
                f"model manifest profile {declared_profile} is not in the approved registry"
            )
        if self.require_commercial_release:
            raise ModelRejectedError(
                "commercial model activation is unavailable until independent qualification "
                "and the production release gate are implemented and approved"
            )

    @staticmethod
    def _enforce_manifest_lifecycle(manifest: dict[str, Any]) -> None:
        """Signed-manifest expiry and revocation, enforced at every use.

        ``revoked: true`` permanently bars the bundle (a superseded-but-valid
        bundle keeps ``revoked`` unset so rollback stays possible).
        ``expires_at`` is an ISO-8601 datetime; a bundle past expiry fails
        closed everywhere it is loaded, including already-active models.
        """
        if manifest.get("revoked") is True:
            raise ModelRejectedError("model bundle has been revoked by its signer")
        expires_at = manifest.get("expires_at")
        if expires_at is None:
            return
        try:
            expiry = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ModelRejectedError(
                f"manifest expires_at is not ISO-8601: {expires_at!r}"
            ) from exc
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=UTC)
        if expiry <= datetime.now(UTC):
            raise ModelRejectedError(f"model bundle expired at {expires_at}")

    def _manifest_profile_registered(self, profile_key: str) -> bool:
        """A manifest may bind itself to one currency profile; unknown bindings fail closed."""
        try:
            uow = self.uow_factory()
        except Exception:  # noqa: BLE001 - no DB handle means no registry proof
            return False
        if uow is None:
            return False
        with uow as unit:
            return any(record.key == profile_key for record in unit.profiles.all())

    # ------------------------------------------------------------------
    @staticmethod
    def _materialise(key: str) -> bytes:
        if key.strip().startswith("-----BEGIN"):
            return key.encode("utf-8")
        path = Path(key)
        if not path.is_file():
            raise ModelRejectedError(f"pinned model key not found: {key}")
        return path.read_bytes()

    def _verify(self, manifest: dict[str, Any], signature: str) -> str:
        if not self.pinned_public_keys:
            raise ModelRejectedError(
                "no pinned model signing keys are configured; refusing unsigned models"
            )
        payload = canonical_manifest_bytes(manifest)
        for key in self.pinned_public_keys:
            if verify_signature(key, payload, signature):
                return public_key_fingerprint(key)
        raise ModelRejectedError("model manifest signature does not match any pinned key")

    # ------------------------------------------------------------------
    def register(
        self,
        *,
        actor: Any,
        manifest_bytes: bytes,
        signature: str,
        artifact: bytes,
        filename: str,
    ) -> tuple[ModelVersion, ApprovalRequest]:
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may register models")
        try:
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelRejectedError(f"manifest is not valid JSON: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ModelRejectedError("manifest must be a JSON object")
        missing = [field for field in REQUIRED_MANIFEST_FIELDS if not manifest.get(field)]
        if missing:
            raise ModelRejectedError(f"manifest is missing fields: {', '.join(missing)}")
        if not artifact:
            raise ModelRejectedError("model artifact is empty")

        artifact_sha = sha256_hex(artifact)
        declared = manifest.get("artifact_sha256")
        if declared and str(declared).lower() != artifact_sha:
            raise ModelRejectedError(
                f"artifact digest mismatch: manifest says {declared}, uploaded file is {artifact_sha}"
            )
        manifest["artifact_sha256"] = artifact_sha
        key_fingerprint = self._verify(manifest, signature)
        # An expired or signer-revoked bundle may never enter the registry.
        self._enforce_manifest_lifecycle(manifest)
        declared_profile = manifest.get("profile_key")
        if declared_profile and not self._manifest_profile_registered(str(declared_profile)):
            raise ModelRejectedError(
                f"model manifest profile {declared_profile} is not in the approved registry"
            )

        storage_key, digest = self.bundle_store.put(filename, artifact)
        self.bundle_store.write_manifest(storage_key, manifest)

        with self.uow_factory() as uow:
            if uow.models.by_name_version(str(manifest["name"]), str(manifest["version"])):
                raise PolicyViolation("this model name/version is already registered")
            model = uow.models.add(
                ModelVersion(
                    name=str(manifest["name"]),
                    version=str(manifest["version"]),
                    kind=str(manifest["kind"]),
                    sha256=digest,
                    signature=signature,
                    signing_key_id=key_fingerprint,
                    storage_key=storage_key,
                    manifest=manifest,
                    metrics=manifest.get("metrics", {}),
                    status="REGISTERED",
                )
            )
            approval = uow.approvals.add(
                ApprovalRequest(
                    kind="model.activate",
                    resource_type="model_version",
                    resource_id=model.id,
                    payload={"model_id": model.id, "name": model.name, "version": model.version},
                    status="PENDING",
                    maker_id=actor.id,
                )
            )
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="model.registered",
                resource_type="model_version",
                resource_id=model.id,
                payload={
                    "name": model.name,
                    "version": model.version,
                    "kind": model.kind,
                    "artifact_sha256": digest,
                    "signing_key_id": key_fingerprint,
                    "approval_id": approval.id,
                },
            )
            uow.commit()
            return model, approval

    # ------------------------------------------------------------------
    def apply_activation(self, approval: ApprovalRequest, uow=None) -> ModelVersion:
        model_id = approval.payload.get("model_id")
        if uow is None:
            raise PolicyViolation("activation must be applied in the checker transaction")
        if uow is not None:
            model = uow.models.get(model_id)
            if model is None:
                raise PolicyViolation("model referenced by approval no longer exists")
            self.verify_for_activation(model)
            uow.models.activate(model, actor_id=approval.checker_id or "")
            uow.audit.append(
                actor=approval.checker_id or "unknown",
                actor_role="ADMIN",
                action="model.activated",
                resource_type="model_version",
                resource_id=model.id,
                payload={"name": model.name, "version": model.version, "kind": model.kind},
            )
            return model

    # ------------------------------------------------------------------
    def activation_check(self, *, model_id: str) -> dict[str, Any]:
        """Live eligibility preview for activation (used by the portal's smart buttons)."""
        with self.uow_factory() as uow:
            model = uow.models.get(model_id)
            if model is None:
                raise PolicyViolation("model not found")
            manifest = model.manifest or {}
            checks: list[dict[str, Any]] = []
            checks.append(
                {
                    "name": "status",
                    "ok": model.status != "ACTIVE",
                    "detail": f"current status {model.status}",
                }
            )
            bound = manifest.get("profile_key")
            binding_ok = not bound or self._manifest_profile_registered(str(bound))
            checks.append(
                {
                    "name": "profile_binding",
                    "ok": binding_ok,
                    "detail": (
                        f"bound to {bound}" if bound else "unbound (applies to any profile)"
                    ),
                }
            )
            try:
                self.verify_for_activation(model)
                checks.append(
                    {
                        "name": "signature_digest_lifecycle",
                        "ok": True,
                        "detail": "signature, artifact digest and lifecycle verified",
                    }
                )
            except Exception as exc:  # noqa: BLE001 - preview reports the failure, never raises
                checks.append(
                    {
                        "name": "signature_digest_lifecycle",
                        "ok": False,
                        "detail": str(exc),
                    }
                )
            return {
                "model_id": model.id,
                "eligible": all(c["ok"] for c in checks),
                "checks": checks,
            }

    def propose_rollback(self, *, kind: str, actor: Any) -> ApprovalRequest:
        """Queue a checker decision to roll back to the previous active model.

        Rollback changes which model is ACTIVE, so it follows the same
        maker-checker governance as activation instead of a direct swap.
        The target is re-verified again when the checker approves.
        """
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may propose rollbacks")
        with self.uow_factory() as uow:
            active = uow.models.active(kind)
            if active is None:
                raise PolicyViolation(f"no active {kind} model to roll back from")
            previous = uow.models.previous_active(kind)
            if previous is None:
                raise PolicyViolation(f"no previous {kind} model available for rollback")
            self.verify_for_activation(previous)
            pending = [
                a
                for a in uow.approvals.pending_for("model.rollback")
                if (a.payload or {}).get("kind") == kind
            ]
            if pending:
                raise PolicyViolation(f"rollback already proposed ({pending[0].id})")
            approval = uow.approvals.add(
                ApprovalRequest(
                    kind="model.rollback",
                    resource_type="model_version",
                    resource_id=previous.id,
                    payload={
                        "kind": kind,
                        "from_model_id": active.id,
                        "to_model_id": previous.id,
                        "from_version": active.version,
                        "to_version": previous.version,
                    },
                    status="PENDING",
                    maker_id=actor.id,
                )
            )
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="model.rollback_proposed",
                resource_type="model_version",
                resource_id=previous.id,
                payload={
                    "kind": kind,
                    "from": {"id": active.id, "version": active.version},
                    "to": {"id": previous.id, "version": previous.version},
                    "approval_id": approval.id,
                },
            )
            uow.commit()
            return approval

    def apply_rollback(self, approval: ApprovalRequest, uow=None) -> ModelVersion:
        """Apply a checker-approved rollback inside the decider transaction.

        The demoted model becomes SUPERSEDED (like any activation swap), so
        a further rollback toggles back — no one-off ROLLED_BACK state.
        """
        if uow is None:
            raise PolicyViolation("rollback must be applied in the checker transaction")
        payload = approval.payload or {}
        kind = payload.get("kind")
        target = uow.models.get(payload.get("to_model_id"))
        if target is None:
            raise PolicyViolation("rollback target model no longer exists")
        if target.status == "ACTIVE":
            raise PolicyViolation("rollback target is already active")
        self.verify_for_activation(target)
        current = uow.models.active(kind)
        from_info = {"id": current.id, "version": current.version} if current is not None else None
        uow.models.activate(target, actor_id=approval.checker_id or "")
        uow.audit.append(
            actor=approval.checker_id or "unknown",
            actor_role="ADMIN",
            action="model.rolled_back",
            resource_type="model_version",
            resource_id=target.id,
            payload={
                "kind": kind,
                "from": from_info,
                "to": {"id": target.id, "version": target.version},
                "approval_id": approval.id,
            },
        )
        return target

    # ------------------------------------------------------------------
    def suspend(self, *, model_id: str, actor: Any) -> ModelVersion:
        """Immediately suspend the ACTIVE model of its kind (fail-closed stop).

        Suspension is the incident response path: one administrator can stop a
        deployed model instantly (audited). Reactivation always requires a
        fresh checker approval via :meth:`propose_activation`.
        """
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may suspend models")
        with self.uow_factory() as uow:
            model = uow.models.get(model_id)
            if model is None:
                raise PolicyViolation("model not found")
            if model.status != "ACTIVE":
                raise PolicyViolation(
                    f"only an ACTIVE model can be suspended (current status: {model.status})"
                )
            uow.models.suspend(model)
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="model.suspended",
                resource_type="model_version",
                resource_id=model.id,
                payload={"name": model.name, "version": model.version, "kind": model.kind},
            )
            uow.commit()
            return model

    def delete_model(self, *, model_id: str, actor: Any) -> None:
        """Permanently remove a non-active model version and its artifact (audited).

        The ACTIVE model of a kind cannot be deleted (suspend or replace it
        first) so a deletion can never silently un-deploy serving evidence.
        Pending approvals for the model are withdrawn with it; decided
        approval history and past decisions keep their audit trail.
        """
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may delete models")
        with self.uow_factory() as uow:
            model = uow.models.get(model_id)
            if model is None:
                raise PolicyViolation("model not found")
            if model.status == "ACTIVE":
                raise PolicyViolation(
                    "cannot delete the active model; suspend it or activate a replacement first"
                )
            pending_removed = 0
            for kind in ("model.activate", "model.rollback"):
                for approval in uow.approvals.pending_for(kind):
                    if approval.resource_id == model.id:
                        uow.approvals.delete(approval)
                        pending_removed += 1
            payload = {
                "name": model.name,
                "version": model.version,
                "kind": model.kind,
                "status_before": model.status,
                "pending_approvals_removed": pending_removed,
            }
            storage_key = model.storage_key
            uow.models.delete(model)
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="model.deleted",
                resource_type="model_version",
                resource_id=model_id,
                payload=payload,
            )
            uow.commit()
        try:
            self.bundle_store.delete(storage_key)
        except Exception:  # noqa: BLE001 - row is gone; artifact purge is best-effort
            logger.exception("failed to purge deleted model artifact %s", storage_key)

    def propose_activation(self, *, model_id: str, actor: Any) -> ApprovalRequest:
        """Queue a checker decision to (re)activate a SUSPENDED/SUPERSEDED model."""
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may propose model activation")
        with self.uow_factory() as uow:
            model = uow.models.get(model_id)
            if model is None:
                raise PolicyViolation("model not found")
            if model.status == "ACTIVE":
                raise PolicyViolation("model is already active")
            if model.status == "REGISTERED":
                raise PolicyViolation(
                    "registered models already have a pending activation from registration; approve it instead"
                )
            self.verify_for_activation(model)
            pending = [
                a for a in uow.approvals.pending_for("model.activate") if a.resource_id == model.id
            ]
            if pending:
                raise PolicyViolation(f"activation already proposed ({pending[0].id})")
            approval = uow.approvals.add(
                ApprovalRequest(
                    kind="model.activate",
                    resource_type="model_version",
                    resource_id=model.id,
                    payload={"model_id": model.id, "name": model.name, "version": model.version},
                    status="PENDING",
                    maker_id=actor.id,
                )
            )
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="model.activation_proposed",
                resource_type="model_version",
                resource_id=model.id,
                payload={
                    "name": model.name,
                    "version": model.version,
                    "kind": model.kind,
                    "previous_status": model.status,
                    "approval_id": approval.id,
                },
            )
            uow.commit()
            return approval

    # ------------------------------------------------------------------
    def list(self, kind: str | None = None) -> Sequence[ModelVersion]:
        with self.uow_factory() as uow:
            models = uow.models.list()
            return [m for m in models if kind is None or m.kind == kind]

    def active(self, kind: str) -> ModelVersion | None:
        with self.uow_factory() as uow:
            return uow.models.active(kind)
