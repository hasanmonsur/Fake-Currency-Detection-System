"""Cryptographic primitives: authenticated encryption, hashing and Ed25519."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ENVELOPE_MAGIC = b"BNAI1"
NONCE_BYTES = 12


class CryptoError(ValueError):
    pass


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hmac_sha256(key: bytes, message: bytes) -> bytes:
    return hmac.new(key, message, hashlib.sha256).digest()


class AesGcmCipher:
    """AES-256-GCM envelope with a random nonce and a versioned magic header."""

    def __init__(self, master_key: str, *, context: bytes = b"banknoteai/evidence/v1") -> None:
        if not master_key:
            raise CryptoError("master key is required")
        derived = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b"banknoteai-static-salt",
            info=context,
        ).derive(master_key.encode("utf-8"))
        self._aead = AESGCM(derived)

    def encrypt(self, plaintext: bytes, *, aad: bytes | None = None) -> bytes:
        nonce = os.urandom(NONCE_BYTES)
        ciphertext = self._aead.encrypt(nonce, plaintext, aad)
        return ENVELOPE_MAGIC + nonce + ciphertext

    def decrypt(self, envelope: bytes, *, aad: bytes | None = None) -> bytes:
        if not envelope.startswith(ENVELOPE_MAGIC):
            raise CryptoError("unsupported evidence envelope")
        body = envelope[len(ENVELOPE_MAGIC) :]
        if len(body) <= NONCE_BYTES:
            raise CryptoError("truncated evidence envelope")
        nonce, ciphertext = body[:NONCE_BYTES], body[NONCE_BYTES:]
        try:
            return self._aead.decrypt(nonce, ciphertext, aad)
        except Exception as exc:
            raise CryptoError("evidence authentication failed") from exc


@dataclass(frozen=True, slots=True)
class SigningKeyPair:
    key_id: str
    private_key_pem: bytes

    def public_pem(self) -> bytes:
        private = serialization.load_pem_private_key(self.private_key_pem, password=None)
        return private.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )


def generate_signing_keypair(key_id: str | None = None) -> SigningKeyPair:
    private = Ed25519PrivateKey.generate()
    pem = private.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    digest = hashlib.sha256(private.public_key().public_bytes_raw()).hexdigest()
    return SigningKeyPair(key_id=key_id or f"ed25519-{digest[:16]}", private_key_pem=pem)


def sign_bytes(private_key_pem: bytes, payload: bytes) -> str:
    private = serialization.load_pem_private_key(private_key_pem, password=None)
    return base64.b64encode(private.sign(payload)).decode("ascii")


def verify_signature(public_key_pem: bytes | str, payload: bytes, signature_b64: str) -> bool:
    if isinstance(public_key_pem, str):
        public_key_pem = public_key_pem.encode("utf-8")
    public = serialization.load_pem_public_key(public_key_pem)
    if not isinstance(public, Ed25519PublicKey):
        raise CryptoError("signing key is not Ed25519")
    try:
        public.verify(base64.b64decode(signature_b64), payload)
        return True
    except (InvalidSignature, ValueError):
        return False


def public_key_fingerprint(public_key_pem: bytes | str) -> str:
    if isinstance(public_key_pem, str):
        public_key_pem = public_key_pem.encode("utf-8")
    public = serialization.load_pem_public_key(public_key_pem)
    return hashlib.sha256(public.public_bytes_raw()).hexdigest()
