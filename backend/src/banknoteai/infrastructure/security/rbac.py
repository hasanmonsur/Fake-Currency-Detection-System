"""Role-based access control.

Permissions are coarse-grained capabilities; ownership checks (an operator may
only read *their own* decisions) live in the application services because they
need the resource, not just the role.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from ...domain.enums import ActorRole


class Permission(StrEnum):
    DECISION_CREATE = "decision:create"
    DECISION_READ = "decision:read"
    DECISION_READ_ALL = "decision:read:all"
    DECISION_REVIEW = "decision:review"
    EVIDENCE_READ = "evidence:read"
    REGISTRY_READ = "registry:read"
    REGISTRY_WRITE = "registry:write"
    REGISTRY_APPROVE = "registry:approve"
    MODEL_READ = "model:read"
    MODEL_WRITE = "model:write"
    MODEL_ACTIVATE = "model:activate"
    AUDIT_READ = "audit:read"
    USER_MANAGE = "user:manage"
    DEVICE_MANAGE = "device:manage"
    SYNC_RUN = "sync:run"


READ_ONLY = frozenset(
    {
        Permission.DECISION_READ,
        Permission.DECISION_READ_ALL,
        Permission.EVIDENCE_READ,
        Permission.REGISTRY_READ,
        Permission.MODEL_READ,
    }
)

ROLE_PERMISSIONS: dict[ActorRole, frozenset[Permission]] = {
    ActorRole.OPERATOR: frozenset(
        {
            Permission.DECISION_CREATE,
            Permission.DECISION_READ,
            Permission.EVIDENCE_READ,
            Permission.REGISTRY_READ,
            Permission.MODEL_READ,
        }
    ),
    ActorRole.SUPERVISOR: READ_ONLY
    | frozenset({Permission.DECISION_CREATE, Permission.DECISION_REVIEW, Permission.AUDIT_READ}),
    ActorRole.AUDITOR: READ_ONLY | frozenset({Permission.AUDIT_READ}),
    ActorRole.ADMIN: frozenset(Permission),
    ActorRole.SERVICE: frozenset(
        {
            Permission.DECISION_CREATE,
            Permission.DECISION_READ_ALL,
            Permission.EVIDENCE_READ,
            Permission.REGISTRY_READ,
            Permission.MODEL_READ,
            Permission.SYNC_RUN,
        }
    ),
}


def permissions_for(role: str) -> frozenset[Permission]:
    try:
        return ROLE_PERMISSIONS[ActorRole(role)]
    except (KeyError, ValueError):
        return frozenset()


def has_permission(role: str, permission: Permission) -> bool:
    return permission in permissions_for(role)


def require_permissions(role: str, required: Iterable[Permission]) -> None:
    missing = [p for p in required if not has_permission(role, p)]
    if missing:
        from ...domain.errors import NotAuthorizedError

        raise NotAuthorizedError(
            f"role {role} lacks permission(s): {', '.join(str(p) for p in missing)}"
        )
