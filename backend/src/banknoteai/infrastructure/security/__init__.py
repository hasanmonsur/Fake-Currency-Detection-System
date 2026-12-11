"""Security adapters (credentials, tokens, crypto, RBAC)."""

from .crypto import (
    AesGcmCipher,
    CryptoError,
    generate_signing_keypair,
    public_key_fingerprint,
    sha256_hex,
    sign_bytes,
    verify_signature,
)
from .jwt import JwtIssuer, TokenError, TokenPair, token_fingerprint
from .passwords import (
    constant_time_equals,
    generate_api_key,
    hash_api_key,
    hash_password,
    needs_rehash,
    verify_password,
)
from .rbac import Permission, has_permission, permissions_for, require_permissions

__all__ = [
    "AesGcmCipher",
    "CryptoError",
    "JwtIssuer",
    "Permission",
    "TokenError",
    "TokenPair",
    "constant_time_equals",
    "generate_api_key",
    "generate_signing_keypair",
    "has_permission",
    "hash_api_key",
    "hash_password",
    "needs_rehash",
    "permissions_for",
    "public_key_fingerprint",
    "require_permissions",
    "sha256_hex",
    "sign_bytes",
    "token_fingerprint",
    "verify_password",
    "verify_signature",
]
