"""Audited account lifecycle with immediate session revocation and admin safeguards."""

from collections.abc import Callable
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError

from ..domain.enums import ActorRole
from ..domain.errors import AuthenticationFailedError, NotAuthorizedError, PolicyViolation
from ..infrastructure.db.models import User
from ..infrastructure.security.passwords import hash_password, verify_password
from ..infrastructure.security.rbac import Permission, permissions_for, require_permissions
from .ports import UnitOfWork


class UserConflictError(PolicyViolation):
    pass


class UserNotFoundError(PolicyViolation):
    pass


def user_view(user: User) -> dict[str, Any]:
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "role": user.role,
        "active": user.active,
        "created_at": user.created_at,
        "last_login_at": user.last_login_at,
        "must_change_password": user.must_change_password,
        "permissions": sorted(str(p) for p in permissions_for(user.role)),
    }


class UserManagementService:
    def __init__(self, uow_factory: Callable[[], UnitOfWork]):
        self.uow_factory = uow_factory

    @staticmethod
    def _actor(uow, actor, *, managing=True):
        current = uow.session.get(User, actor.id, populate_existing=True)
        if current is None or not current.active:
            raise NotAuthorizedError("account is inactive")
        if managing:
            require_permissions(current.role, [Permission.USER_MANAGE])
        return current

    @staticmethod
    def _lock_admins(uow):
        # A common lock set serializes competing admin demotions on PostgreSQL.
        return uow.session.scalars(
            select(User)
            .where(User.role == "ADMIN")
            .order_by(User.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).all()

    @staticmethod
    def _target(uow, user_id):
        user = uow.session.scalar(select(User).where(User.id == user_id).with_for_update())
        if user is None:
            raise UserNotFoundError("user not found")
        return user

    @staticmethod
    def _audit(uow, actor, user, action, payload):
        uow.audit.append(
            actor=actor.username,
            actor_role=actor.role,
            action=action,
            resource_type="user",
            resource_id=user.id,
            payload=payload,
        )

    @staticmethod
    def _revoke(uow, user):
        user.auth_version += 1
        uow.tokens.revoke_all_for_user(user.id)

    def list(self, actor, *, search="", role=None, active=None, limit=25, offset=0):
        with self.uow_factory() as uow:
            self._actor(uow, actor)
            query = select(User)
            if search.strip():
                term = search.strip().casefold()
                query = query.where(
                    or_(
                        func.lower(User.username).contains(term, autoescape=True),
                        func.lower(User.email).contains(term, autoescape=True),
                    )
                )
            if role:
                query = query.where(User.role == str(role))
            if active is not None:
                query = query.where(User.active == active)
            total = uow.session.scalar(select(func.count()).select_from(query.subquery()))
            rows = uow.session.scalars(
                query.order_by(User.created_at.desc(), User.id).offset(offset).limit(limit)
            ).all()
            return {
                "items": [user_view(user) for user in rows],
                "total": total,
                "limit": limit,
                "offset": offset,
            }

    def get(self, actor, user_id):
        with self.uow_factory() as uow:
            self._actor(uow, actor)
            return user_view(self._target(uow, user_id))

    def create(self, actor, *, username, email, password, role, must_change_password=True):
        try:
            with self.uow_factory() as uow:
                self._lock_admins(uow)
                current = self._actor(uow, actor)
                username, email = username.strip().casefold(), email.strip().casefold()
                duplicate = uow.session.scalar(
                    select(User).where(
                        or_(func.lower(User.username) == username, func.lower(User.email) == email)
                    )
                )
                if duplicate:
                    raise UserConflictError("username or email already exists")
                user = uow.users.add(
                    User(
                        username=username,
                        email=email,
                        password_hash=hash_password(password),
                        role=ActorRole(role).value,
                        active=True,
                        must_change_password=must_change_password,
                    )
                )
                self._audit(
                    uow,
                    current,
                    user,
                    "user.created",
                    {
                        "username": user.username,
                        "role": user.role,
                        "must_change_password": must_change_password,
                    },
                )
                uow.commit()
                return user_view(user)
        except IntegrityError as exc:
            raise UserConflictError("username or email already exists") from exc

    def update(self, actor, user_id, changes):
        if not set(changes).issubset({"email", "role", "active"}):
            raise PolicyViolation("unsupported account fields")
        if "role" in changes:
            changes["role"] = ActorRole(changes["role"]).value
        try:
            with self.uow_factory() as uow:
                admins = self._lock_admins(uow)
                current = self._actor(uow, actor)
                user = self._target(uow, user_id)
                if user.id == current.id and (
                    changes.get("active") is False
                    or ("role" in changes and str(changes["role"]) != "ADMIN")
                ):
                    raise PolicyViolation("you cannot deactivate or demote your own account")
                remaining_admin = (
                    changes.get("active", user.active)
                    and str(changes.get("role", user.role)) == "ADMIN"
                )
                if user.active and user.role == "ADMIN" and not remaining_admin:
                    if sum(a.active for a in admins) <= 1:
                        raise PolicyViolation("at least one active administrator is required")
                before = {key: getattr(user, key) for key in changes}
                if "email" in changes:
                    changes["email"] = changes["email"].strip().casefold()
                    duplicate = uow.session.scalar(
                        select(User).where(
                            func.lower(User.email) == changes["email"], User.id != user.id
                        )
                    )
                    if duplicate:
                        raise UserConflictError("email already exists")
                actual = {
                    key: str(value) if key == "role" else value
                    for key, value in changes.items()
                    if getattr(user, key) != value
                }
                for key, value in actual.items():
                    setattr(user, key, value)
                if "role" in actual or "active" in actual:
                    self._revoke(uow, user)
                if actual:
                    self._audit(
                        uow,
                        current,
                        user,
                        "user.updated",
                        {
                            "before": {k: before[k] for k in actual},
                            "after": actual,
                            "sessions_revoked": "role" in actual or "active" in actual,
                        },
                    )
                uow.commit()
                return user_view(user)
        except IntegrityError as exc:
            raise UserConflictError("email already exists") from exc

    def reset_password(self, actor, user_id, password):
        with self.uow_factory() as uow:
            self._lock_admins(uow)
            current = self._actor(uow, actor)
            user = self._target(uow, user_id)
            if user.id == current.id:
                raise PolicyViolation("use Change password to update your own password")
            if verify_password(password, user.password_hash):
                raise PolicyViolation("new password must differ from the current password")
            user.password_hash = hash_password(password)
            user.must_change_password = True
            self._revoke(uow, user)
            self._audit(uow, current, user, "user.password_reset", {"sessions_revoked": True})
            uow.commit()

    def change_password(self, actor, current_password, new_password):
        with self.uow_factory() as uow:
            current = self._actor(uow, actor, managing=False)
            user = self._target(uow, current.id)
            if not verify_password(current_password, user.password_hash):
                raise AuthenticationFailedError("current password is incorrect")
            if verify_password(new_password, user.password_hash):
                raise PolicyViolation("new password must differ from the current password")
            user.password_hash = hash_password(new_password)
            user.must_change_password = False
            self._revoke(uow, user)
            self._audit(uow, current, user, "user.password_changed", {"sessions_revoked": True})
            uow.commit()

    def request_password_reset(
        self, identifier: str, *, ttl_seconds: int = 1800
    ) -> tuple[Any, str] | tuple[None, None]:
        """Issue a single-use reset token for a username/email (None if unknown/inactive)."""
        import hashlib
        import secrets
        from datetime import UTC, datetime, timedelta

        from ..infrastructure.db.models import PasswordResetRecord

        ident = identifier.strip()
        with self.uow_factory() as uow:
            user = (
                uow.users.by_username(ident)
                or uow.users.by_username(ident.casefold())
                or uow.users.by_email(ident)
            )
            if user is None or not user.active:
                return None, None
            token = secrets.token_urlsafe(32)
            now = datetime.now(UTC)
            uow.password_resets.invalidate_open(user.id, now=now)
            uow.password_resets.add(
                PasswordResetRecord(
                    user_id=user.id,
                    token_hash=hashlib.sha256(token.encode()).hexdigest(),
                    expires_at=now + timedelta(seconds=max(ttl_seconds, 60)),
                )
            )
            self._audit(uow, user, user, "user.password_reset_requested", {})
            uow.commit()
            return user, token

    def reset_password_with_token(self, token: str, new_password: str) -> None:
        """Consume a reset token, set the new password and revoke all sessions."""
        import hashlib
        from datetime import UTC, datetime

        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with self.uow_factory() as uow:
            record = uow.password_resets.by_hash(token_hash)
            now = datetime.now(UTC)
            expires_at = record.expires_at if record else None
            if expires_at is not None and expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if record is None or record.used_at is not None or expires_at <= now:
                raise PolicyViolation("reset token is invalid or expired")
            user = self._target(uow, record.user_id)
            if verify_password(new_password, user.password_hash):
                raise PolicyViolation("new password must differ from the current password")
            user.password_hash = hash_password(new_password)
            user.must_change_password = False
            uow.password_resets.consume(record, now=now)
            self._revoke(uow, user)
            self._audit(
                uow, user, user, "user.password_reset_completed", {"sessions_revoked": True}
            )
            uow.commit()

    def revoke_sessions(self, actor, user_id):
        with self.uow_factory() as uow:
            self._lock_admins(uow)
            current = self._actor(uow, actor)
            user = self._target(uow, user_id)
            self._revoke(uow, user)
            self._audit(uow, current, user, "user.sessions_revoked", {})
            uow.commit()
