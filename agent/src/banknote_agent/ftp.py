"""FTP bundle archival: .part upload then atomic rename (plan §6.4)."""

from __future__ import annotations

import ftplib
import logging
from pathlib import Path


class BundleFtpUploader:
    def __init__(
        self,
        host: str,
        *,
        port: int = 21,
        user: str = "anonymous",
        password: str = "",
        remote_root: str = "",
        timeout: float = 120.0,
        ftp_factory=ftplib.FTP,
    ) -> None:
        self._host = host
        self._port = port
        self._user = user
        self._password = password
        self._remote_root = remote_root.strip("/")
        self._timeout = timeout
        self._factory = ftp_factory

    def _ensure_dir(self, ftp, remote_dir: str) -> None:
        current = ""
        for part in remote_dir.split("/"):
            if not part:
                continue
            current = f"{current}/{part}" if current else part
            try:
                ftp.mkd(current)
            except ftplib.error_perm:
                pass  # already exists

    def upload_bundle(self, bundle_dir: Path, remote_subdir: str) -> list[str]:
        """Upload every file in the bundle; returns uploaded remote paths."""
        base = (
            f"{self._remote_root}/{remote_subdir}".strip("/")
            if self._remote_root
            else remote_subdir
        )
        ftp = self._factory()
        uploaded: list[str] = []
        try:
            ftp.connect(self._host, self._port, timeout=self._timeout)
            ftp.login(self._user, self._password)
            try:
                ftp.set_pasv(True)
            except Exception as exc:  # noqa: BLE001 - some servers reject PASV toggling
                logging.getLogger(__name__).debug("set_pasv rejected: %s", exc)
            self._ensure_dir(ftp, base)
            for path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
                relative = path.relative_to(bundle_dir).as_posix()
                remote = f"{base}/{relative}"
                self._ensure_dir(ftp, str(Path(remote).parent.as_posix()))
                partial = remote + ".part"
                with path.open("rb") as handle:
                    ftp.storbinary(f"STOR {partial}", handle)
                ftp.rename(partial, remote)
                uploaded.append(remote)
        finally:
            try:
                ftp.quit()
            except Exception as exc:  # noqa: BLE001 - connection may already be gone
                logging.getLogger(__name__).debug("ftp quit failed (already closed): %s", exc)
        return uploaded
