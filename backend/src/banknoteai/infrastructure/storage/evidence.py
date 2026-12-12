"""Encrypted, content-addressed evidence storage."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..security.crypto import AesGcmCipher, CryptoError, sha256_hex


def confined_path(root: Path, key: str) -> Path:
    path = (root / key).resolve()
    if not path.is_relative_to(root.resolve()) or Path(key).is_absolute():
        raise ValueError("storage key escapes its root")
    return path


@dataclass(frozen=True, slots=True)
class StoredObject:
    sha256: str
    storage_key: str
    size_bytes: int
    encrypted: bool
    content_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "storage_key": self.storage_key,
            "size_bytes": self.size_bytes,
            "encrypted": self.encrypted,
            "content_type": self.content_type,
        }


class EncryptedEvidenceStore:
    """Files are written atomically as ``<sha256>.bin`` and never overwritten."""

    def __init__(
        self,
        root: Path,
        cipher: AesGcmCipher,
        *,
        allow_plaintext: bool = False,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cipher = cipher
        self.allow_plaintext = allow_plaintext

    def _path(self, sha256: str) -> Path:
        return self.root / sha256[:2] / f"{sha256}.bin"

    def put(self, data: bytes, *, content_type: str = "application/octet-stream") -> StoredObject:
        digest = sha256_hex(data)
        path = self._path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            envelope = self.cipher.encrypt(data, aad=digest.encode("ascii"))
            _atomic_write(path, envelope)
        return StoredObject(
            sha256=digest,
            storage_key=f"{digest[:2]}/{digest}.bin",
            size_bytes=len(data),
            encrypted=True,
            content_type=content_type,
        )

    def get(self, storage_key: str, *, expected_sha256: str | None = None) -> bytes:
        path = confined_path(self.root, storage_key)
        if not path.is_file():
            raise FileNotFoundError(storage_key)
        raw = path.read_bytes()
        if self.allow_plaintext and not raw.startswith(b"BNAI1"):
            data = raw
        else:
            digest = expected_sha256 or path.stem
            data = self.cipher.decrypt(raw, aad=digest.encode("ascii"))
        if expected_sha256 and sha256_hex(data) != expected_sha256:
            raise CryptoError("evidence digest mismatch")
        return data

    def delete(self, storage_key: str) -> bool:
        """Remove an evidence blob; True when a file was actually deleted."""
        path = confined_path(self.root, storage_key)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        try:
            path.parent.rmdir()  # tidy the shard directory when it empties
        except OSError:
            pass
        return True

    def metadata(self, storage_key: str) -> dict[str, Any]:
        path = confined_path(self.root, storage_key)
        stat = path.stat()
        return {
            "storage_key": storage_key,
            "size_bytes": stat.st_size,
            "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
        }


class ModelBundleStore:
    """Content-addressed store for signed model bundles (kept separate from evidence)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, filename: str, data: bytes) -> tuple[str, str]:
        digest = sha256_hex(data)
        directory = self.root / digest[:2] / digest
        directory.mkdir(parents=True, exist_ok=True)
        name = Path(filename).name
        if not name or name in (".", "..") or any(c in name for c in '<>:"/\\|?*'):
            raise ValueError("invalid model filename")
        target = directory / name
        if not target.exists():
            _atomic_write(target, data)
        elif sha256_hex(target.read_bytes()) != digest:
            raise ValueError("stored model artifact digest mismatch")
        return f"{digest[:2]}/{digest}/{target.name}", digest

    def get(self, storage_key: str) -> bytes:
        path = confined_path(self.root, storage_key)
        if not path.is_file():
            raise FileNotFoundError(storage_key)
        return path.read_bytes()

    def path(self, storage_key: str) -> Path:
        return confined_path(self.root, storage_key)

    def delete(self, storage_key: str) -> bool:
        """Remove an artifact (and its sidecar manifest); True if a file was removed."""
        path = self.path(storage_key)
        removed = False
        for candidate in (path, path.parent / "manifest.json"):
            try:
                candidate.unlink()
                removed = True
            except FileNotFoundError:
                continue
        for directory in (path.parent, path.parent.parent):
            try:
                directory.rmdir()
            except OSError:
                pass
        return removed

    def write_manifest(self, storage_key: str, manifest: dict[str, Any]) -> None:
        path = self.path(storage_key).parent / "manifest.json"
        _atomic_write(path, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))


def _atomic_write(path: Path, data: bytes) -> None:
    """Unique temporary files prevent simultaneous writers sharing a partial file."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
