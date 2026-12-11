"""Currency registry use cases with maker-checker authorisation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..domain.audit import canonical_payload
from ..domain.errors import MakerCheckerError, NotAuthorizedError, PolicyViolation
from ..infrastructure.db.models import ApprovalRequest, CurrencyProfileRecord
from ..infrastructure.registry_provider import profile_checksum
from ..infrastructure.security.crypto import sha256_hex
from ..registry.loader import profile_from_dict
from .ports import ProfileProviderPort, UnitOfWork

UowFactory = Callable[[], UnitOfWork]


class RegistryService:
    def __init__(self, uow_factory: UowFactory, provider: ProfileProviderPort) -> None:
        self.uow_factory = uow_factory
        self.provider = provider

    # ------------------------------------------------------------------
    def list_profiles(self):
        return self.provider.list()

    def get(self, key: str):
        return self.provider.get(key)

    def get_any(self, key: str):
        """Profile regardless of enabled state (DB record first, provider fallback)."""
        with self.uow_factory() as uow:
            record = uow.profiles.by_key(key)
            uow.commit()
        if record is not None:
            try:
                # Legacy seeded payloads may lack schema_version/key hygiene;
                # normalize exactly like DbProfileProvider._load does.
                payload = dict(record.payload)
                payload.setdefault("schema_version", 1)
                payload.pop("key", None)
                return profile_from_dict(payload)
            except Exception:  # noqa: BLE001 - corrupt stored payload must not 500 the toggle
                return None
        return self.provider.get(key)

    # ------------------------------------------------------------------
    def propose_upsert(self, *, payload: dict[str, Any], maker: Any) -> ApprovalRequest:
        """Validate a profile and queue it for a second administrator to approve."""
        if maker.role != "ADMIN":
            raise NotAuthorizedError("only administrators may propose registry changes")
        profile = profile_from_dict(payload)  # raises RegistryError on bad data
        checksum = profile_checksum(payload)

        with self.uow_factory() as uow:
            existing = uow.profiles.by_key(profile.key)
            if existing is not None and existing.checksum == checksum:
                raise PolicyViolation("proposed profile is identical to the approved version")
            for pending in uow.approvals.pending_for("registry.upsert"):
                if pending.resource_id == profile.key:
                    raise PolicyViolation(
                        f"a change for {profile.key} is already awaiting approval ({pending.id})"
                    )
            approval = uow.approvals.add(
                ApprovalRequest(
                    kind="registry.upsert",
                    resource_type="currency_profile",
                    resource_id=profile.key,
                    payload={"profile": payload, "checksum": checksum},
                    status="PENDING",
                    maker_id=maker.id,
                )
            )
            uow.audit.append(
                actor=maker.username,
                actor_role=maker.role,
                action="registry.change_proposed",
                resource_type="currency_profile",
                resource_id=profile.key,
                payload={
                    "approval_id": approval.id,
                    "version": profile.profile_version,
                    "checksum": checksum,
                },
            )
            uow.commit()
            return approval

    # ------------------------------------------------------------------
    def apply_approval(self, approval: ApprovalRequest, uow=None) -> None:
        """Write an approved profile. Called inside the approver's transaction."""
        profile = profile_from_dict(approval.payload["profile"])
        checksum = approval.payload.get("checksum") or profile_checksum(approval.payload["profile"])
        if uow is None:
            raise PolicyViolation("approval must be applied in the checker transaction")
        if uow is not None:
            existing = uow.profiles.by_key(profile.key)
            if existing is None:
                uow.profiles.upsert(
                    CurrencyProfileRecord(
                        key=profile.key,
                        version=profile.profile_version,
                        payload=approval.payload["profile"],
                        checksum=checksum,
                        enabled=profile.enabled,
                        approved_by=approval.checker_id,
                    )
                )
            else:
                existing.payload = approval.payload["profile"]
                existing.version = profile.profile_version
                existing.checksum = checksum
                existing.enabled = profile.enabled
                existing.approved_by = approval.checker_id

    # ------------------------------------------------------------------
    def set_enabled(self, *, key: str, enabled: bool, actor: Any) -> None:
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may enable or disable profiles")
        with self.uow_factory() as uow:
            record = uow.profiles.by_key(key)
            if record is None:
                raise PolicyViolation(f"unknown profile {key}")
            record.enabled = enabled
            checksum = sha256_hex(canonical_payload({"key": key, "enabled": enabled}))
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="registry.profile_state_changed",
                resource_type="currency_profile",
                resource_id=key,
                payload={"enabled": enabled, "state_digest": checksum},
            )
            uow.commit()
        self.provider.reload()

    def delete_profile(self, *, key: str, actor: Any) -> None:
        """Permanently remove a currency profile from the registry (audited).

        Historical decisions keep their profile_key label; only the registry
        entry goes away, so the profile can no longer be used for new
        analyses. Bundled seeding will not resurrect it once its bundled
        profile file has been removed from the registry directory.
        """
        if actor.role != "ADMIN":
            raise NotAuthorizedError("only administrators may delete profiles")
        with self.uow_factory() as uow:
            record = uow.profiles.by_key(key)
            if record is None:
                raise PolicyViolation(f"unknown profile {key}")
            checksum = sha256_hex(
                canonical_payload({"key": key, "deleted": True, "version": record.version})
            )
            uow.profiles.delete_by_key(key)
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="registry.profile_deleted",
                resource_type="currency_profile",
                resource_id=key,
                payload={"profile_version": record.version, "state_digest": checksum},
            )
            uow.commit()
        self.provider.reload()


class ProfileApprovalError(MakerCheckerError):
    pass


__all__ = ["ProfileApprovalError", "RegistryService"]
