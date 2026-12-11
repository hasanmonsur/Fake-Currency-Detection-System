"""JWT issuing and verification (HS256 for dev, RS256 for production)."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt

from ...config import Settings


class TokenError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class TokenPair:
    access_token: str
    refresh_token: str
    token_type: str
    expires_in: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "token_type": self.token_type,
            "expires_in": self.expires_in,
        }


class JwtIssuer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.algorithm = settings.jwt_algorithm
        self._signing_key: Any = settings.jwt_secret
        self._verification_key: Any = settings.jwt_secret
        if self.algorithm.startswith("RS") or self.algorithm.startswith("ES"):
            if not settings.jwt_private_key_path or not settings.jwt_public_key_path:
                raise ValueError(
                    "RS/ES algorithms require jwt_private_key_path and jwt_public_key_path"
                )
            self._signing_key = Path(settings.jwt_private_key_path).read_text(encoding="utf-8")
            self._verification_key = Path(settings.jwt_public_key_path).read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    def _encode(self, claims: dict[str, Any]) -> str:
        return jwt.encode(claims, self._signing_key, algorithm=self.algorithm)

    def issue_access(
        self,
        *,
        user_id: str,
        username: str,
        role: str,
        permissions: list[str] | None = None,
        ttl_seconds: int | None = None,
        auth_version: int = 0,
    ) -> tuple[str, int, str]:
        now = datetime.now(UTC)
        ttl = int(ttl_seconds or self.settings.access_token_ttl_seconds)
        jti = str(uuid.uuid4())
        payload = {
            "sub": user_id,
            "username": username,
            "role": role,
            "permissions": permissions or [],
            "typ": "access",
            "ver": auth_version,
            "jti": jti,
            "iat": int(now.timestamp()),
            "nbf": int(now.timestamp()),
            "exp": int((now + timedelta(seconds=ttl)).timestamp()),
            "iss": self.settings.jwt_issuer,
            "aud": self.settings.jwt_audience,
        }
        return self._encode(payload), ttl, jti

    def issue_refresh(
        self, *, user_id: str, ttl_seconds: int | None = None, auth_version: int = 0
    ) -> tuple[str, str, datetime]:
        now = datetime.now(UTC)
        ttl = int(ttl_seconds or self.settings.refresh_token_ttl_seconds)
        jti = str(uuid.uuid4())
        expires_at = now + timedelta(seconds=ttl)
        payload = {
            "sub": user_id,
            "typ": "refresh",
            "ver": auth_version,
            "jti": jti,
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
            "iss": self.settings.jwt_issuer,
            "aud": self.settings.jwt_audience,
        }
        return self._encode(payload), jti, expires_at

    # ------------------------------------------------------------------
    def decode(self, token: str, *, expected_type: str = "access") -> dict[str, Any]:
        try:
            claims = jwt.decode(
                token,
                self._verification_key,
                algorithms=[self.algorithm],
                audience=self.settings.jwt_audience,
                issuer=self.settings.jwt_issuer,
                leeway=30,
                options={"require": ["exp", "iat", "sub", "jti"]},
            )
        except jwt.PyJWTError as exc:
            raise TokenError(f"invalid token: {exc}") from exc
        if claims.get("typ") != expected_type:
            raise TokenError(f"expected a {expected_type} token")
        return claims

    def issue_pair(
        self, *, user_id: str, username: str, role: str, auth_version: int = 0
    ) -> tuple[TokenPair, str, str, datetime]:
        from .rbac import permissions_for

        access, ttl, _ = self.issue_access(
            user_id=user_id,
            username=username,
            role=role,
            auth_version=auth_version,
            permissions=sorted(str(p) for p in permissions_for(role)),
        )
        refresh, jti, expires_at = self.issue_refresh(user_id=user_id, auth_version=auth_version)
        pair = TokenPair(
            access_token=access,
            refresh_token=refresh,
            token_type="Bearer",
            expires_in=ttl,
        )
        return pair, jti, refresh, expires_at


def token_fingerprint(token: str) -> str:
    """Store only a fingerprint of refresh tokens at rest."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_secret(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)
