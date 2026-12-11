"""Authentication, refresh-token rotation and device enrolment."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from ..domain.enums import ActorRole, DeviceStatus
from ..domain.errors import (
    AuthenticationFailedError,
    NotAuthorizedError,
    PolicyViolation,
)
from ..infrastructure.db.models import Device, RefreshToken, User
from ..infrastructure.security.passwords import (
    constant_time_equals,
    generate_api_key,
    hash_api_key,
    hash_password,
    verify_password,
)
from ..infrastructure.security.rbac import permissions_for
from .ports import TokenIssuerPort, UnitOfWork

UowFactory = Callable[[], UnitOfWork]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class AuthService:
    def __init__(
        self,
        uow_factory: UowFactory,
        tokens: TokenIssuerPort,
        *,
        lockout_threshold: int = 5,
        lockout_window_seconds: int = 900,
    ) -> None:
        self.uow_factory = uow_factory
        self.tokens = tokens
        self.lockout_threshold = lockout_threshold
        self.lockout_window_seconds = lockout_window_seconds

    # ------------------------------------------------------------------
    def bootstrap_user(self, *, username: str, email: str, password: str, role: ActorRole) -> User:
        username, email = username.strip().casefold(), email.strip().casefold()
        with self.uow_factory() as uow:
            if uow.users.list():
                raise PolicyViolation("bootstrap is disabled after the first user is created")
            if role != ActorRole.ADMIN:
                raise PolicyViolation("the bootstrap user must be an administrator")
            existing = uow.users.by_username(username)
            if existing is not None:
                raise PolicyViolation(f"user {username!r} already exists")
            user = uow.users.add(
                User(
                    username=username,
                    email=email,
                    password_hash=hash_password(password),
                    role=str(role),
                    active=True,
                )
            )
            uow.audit.append(
                actor="system",
                actor_role="SYSTEM",
                action="user.created",
                resource_type="user",
                resource_id=user.id,
                payload={"username": username, "role": str(role)},
            )
            uow.commit()
            return user

    # ------------------------------------------------------------------
    def login(self, username: str, password: str, *, actor_ip: str | None = None) -> dict[str, Any]:
        from datetime import timedelta

        with self.uow_factory() as uow:
            user = uow.users.by_username(username.strip().casefold())
            identity = user.username if user is not None else username.strip().casefold()
            failures = uow.audit.count_recent(
                action="auth.login_failed",
                actor=identity,
                since=_utcnow() - timedelta(seconds=self.lockout_window_seconds),
            )
            locked = failures >= self.lockout_threshold
            if (
                locked
                or user is None
                or not user.active
                or not verify_password(password, user.password_hash)
            ):
                uow.audit.append(
                    actor=identity or "unknown",
                    actor_role="ANONYMOUS",
                    action="auth.login_failed",
                    resource_type="user",
                    resource_id=user.id if user is not None else None,
                    payload={"ip": actor_ip or "", "locked_out": locked},
                )
                uow.commit()
                raise AuthenticationFailedError("invalid credentials")

            pair, jti, refresh_token, expires_at = self.tokens.issue_pair(
                user_id=user.id,
                username=user.username,
                role=user.role,
                auth_version=user.auth_version,
            )
            uow.tokens.add(
                RefreshToken(
                    user_id=user.id,
                    token_hash=hash_api_key(refresh_token),
                    expires_at=expires_at,
                )
            )
            uow.users.touch_login(user)
            uow.audit.append(
                actor=user.username,
                actor_role=user.role,
                action="auth.login_succeeded",
                resource_type="user",
                resource_id=user.id,
                payload={"ip": actor_ip or "", "jti": jti},
            )
            uow.commit()
            return {
                **pair.to_dict(),
                "user": {
                    "id": user.id,
                    "username": user.username,
                    "role": user.role,
                    "permissions": sorted(str(p) for p in permissions_for(user.role)),
                    "must_change_password": user.must_change_password,
                },
            }

    # ------------------------------------------------------------------
    def refresh(self, refresh_token: str) -> dict[str, Any]:
        claims = self.tokens.decode(refresh_token, expected_type="refresh")
        token_hash = hash_api_key(refresh_token)
        with self.uow_factory() as uow:
            stored = uow.tokens.by_hash(token_hash)
            if stored is None or stored.revoked_at is not None:
                raise AuthenticationFailedError("refresh token has been revoked")
            expires_at = stored.expires_at
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if expires_at <= _utcnow():
                raise AuthenticationFailedError("refresh token has expired")
            user = uow.users.get(claims["sub"])
            if user is None or not user.active:
                raise AuthenticationFailedError("user is no longer active")
            if claims.get("ver", 0) != user.auth_version:
                raise AuthenticationFailedError("session has been revoked")

            uow.tokens.revoke(stored)
            pair, jti, new_refresh, new_expiry = self.tokens.issue_pair(
                user_id=user.id,
                username=user.username,
                role=user.role,
                auth_version=user.auth_version,
            )
            uow.tokens.add(
                RefreshToken(
                    user_id=user.id,
                    token_hash=hash_api_key(new_refresh),
                    expires_at=new_expiry,
                )
            )
            uow.audit.append(
                actor=user.username,
                actor_role=user.role,
                action="auth.token_refreshed",
                resource_type="user",
                resource_id=user.id,
                payload={"jti": jti},
            )
            uow.commit()
            return {
                **pair.to_dict(),
                "user": {
                    "id": user.id,
                    "username": user.username,
                    "role": user.role,
                    "permissions": sorted(str(p) for p in permissions_for(user.role)),
                    "must_change_password": user.must_change_password,
                },
            }

    # ------------------------------------------------------------------
    def logout(self, refresh_token: str) -> None:
        token_hash = hash_api_key(refresh_token)
        with self.uow_factory() as uow:
            stored = uow.tokens.by_hash(token_hash)
            if stored is not None and stored.revoked_at is None:
                uow.tokens.revoke(stored)
                uow.audit.append(
                    actor=stored.user_id,
                    actor_role="SYSTEM",
                    action="auth.logout",
                    resource_type="user",
                    resource_id=stored.user_id,
                    payload={},
                )
            uow.commit()


class DeviceService:
    def __init__(self, uow_factory: UowFactory, settings) -> None:
        self.uow_factory = uow_factory
        self.settings = settings

    # ------------------------------------------------------------------
    def enrol(
        self,
        *,
        actor: User,
        name: str,
        serial_number: str,
        model: str = "generic",
        location: str = "",
        channels: Sequence[str] = ("RGB_FRONT",),
    ) -> tuple[Device, str]:
        if actor.role not in (ActorRole.ADMIN, ActorRole.SUPERVISOR):
            raise NotAuthorizedError("only administrators or supervisors may enrol devices")
        api_key = generate_api_key("dev")
        with self.uow_factory() as uow:
            if uow.devices.by_serial(serial_number) is not None:
                raise PolicyViolation(f"device serial {serial_number!r} is already enrolled")
            device = uow.devices.add(
                Device(
                    name=name,
                    serial_number=serial_number,
                    model=model,
                    location=location,
                    channels=list(channels),
                    status=str(DeviceStatus.OK),
                    key_hash=hash_api_key(api_key),
                    enrolled_by=actor.id,
                )
            )
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="device.enrolled",
                resource_type="device",
                resource_id=device.id,
                payload={"serial_number": serial_number, "channels": list(channels)},
            )
            uow.commit()
            return device, api_key

    # ------------------------------------------------------------------
    def authenticate(self, device_id: str, api_key: str) -> Device:
        with self.uow_factory() as uow:
            device = uow.devices.get(device_id)
            if device is None or not constant_time_equals(device.key_hash, hash_api_key(api_key)):
                raise AuthenticationFailedError("invalid device credentials")
            if device.status == DeviceStatus.ERROR:
                raise PolicyViolation("device is disabled by an administrator")
            uow.devices.touch(device)
            uow.commit()
            return device

    # ------------------------------------------------------------------
    def list(self) -> Sequence[Device]:
        with self.uow_factory() as uow:
            return uow.devices.list()

    def set_status(self, *, actor: User, device_id: str, status: DeviceStatus) -> Device:
        if actor.role not in (ActorRole.ADMIN, ActorRole.SUPERVISOR):
            raise NotAuthorizedError("insufficient role")
        with self.uow_factory() as uow:
            device = uow.devices.get(device_id)
            if device is None:
                raise PolicyViolation("unknown device")
            device.status = str(status)
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="device.status_changed",
                resource_type="device",
                resource_id=device.id,
                payload={"status": str(status)},
            )
            uow.commit()
            return device


def generate_device_secret() -> str:
    return secrets.token_urlsafe(32)
