"""Central BankNoteAI REST client for capture sessions (stdlib urllib)."""

from __future__ import annotations

import json
import uuid
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class CentralError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class CentralClient:
    """Operator-JWT + device-key client for the captures workflow."""

    def __init__(
        self,
        base_url: str,
        *,
        operator_user: str,
        operator_password: str,
        device_id: str,
        device_key: str,
        timeout: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._user = operator_user
        self._password = operator_password
        self.device_id = device_id
        self._device_key = device_key
        self._timeout = timeout
        self._token: str | None = None

    # -- low level ------------------------------------------------------
    def _login(self) -> str:
        body = json.dumps({"username": self._user, "password": self._password}).encode()
        request = Request(
            f"{self.base_url}/api/v1/auth/login",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self._timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError) as exc:
            raise CentralError(f"login failed: {exc}") from exc
        self._token = str(payload["access_token"])
        return self._token

    def _call(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        raw_body: bytes | None = None,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
        _retry_auth: bool = True,
    ) -> dict[str, Any]:
        token = self._token or self._login()
        headers = {"Authorization": f"Bearer {token}"}
        if extra_headers:
            headers.update(extra_headers)
        data: bytes | None = None
        if json_body is not None:
            data = json.dumps(json_body).encode()
            headers["Content-Type"] = "application/json"
        elif raw_body is not None:
            data = raw_body
            if content_type:
                headers["Content-Type"] = content_type
        request = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self._timeout) as response:
                text = response.read().decode("utf-8")
                return json.loads(text) if text else {}
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401 and _retry_auth:
                self._token = None
                return self._call(
                    method,
                    path,
                    json_body=json_body,
                    raw_body=raw_body,
                    content_type=content_type,
                    extra_headers=extra_headers,
                    _retry_auth=False,
                )
            raise CentralError(
                f"{method} {path} -> HTTP {exc.code}: {body[:400]}", status=exc.code, body=body
            ) from exc
        except URLError as exc:
            raise CentralError(f"{method} {path} unreachable: {exc.reason}") from exc

    # -- captures workflow ----------------------------------------------
    def start_session(self, profile_key: str | None) -> str:
        result = self._call(
            "POST",
            "/api/v1/captures/",
            json_body={"device_id": self.device_id, "profile_key": profile_key},
            extra_headers={"X-Device-Key": self._device_key},
        )
        return str(result["id"])

    def upload_frame(
        self, session_id: str, channel: str, data: bytes, filename: str, content_type: str
    ) -> dict[str, Any]:
        boundary = "----BankNoteAgent" + uuid.uuid4().hex
        body = (
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode()
            + data
            + f"\r\n--{boundary}--\r\n".encode()
        )
        return self._call(
            "POST",
            f"/api/v1/captures/{session_id}/frames?channel={channel}",
            raw_body=body,
            content_type=f"multipart/form-data; boundary={boundary}",
        )

    def upload_measurement(
        self, session_id: str, channel: str, values: dict[str, float], calibration_id: str
    ) -> dict[str, Any]:
        return self._call(
            "POST",
            f"/api/v1/captures/{session_id}/measurements",
            json_body={
                "channel": channel,
                "values": values,
                "calibration_id": calibration_id,
            },
        )

    def complete(self, session_id: str) -> dict[str, Any]:
        return self._call("POST", f"/api/v1/captures/{session_id}/complete")

    def analyze(self, session_id: str) -> dict[str, Any]:
        return self._call("POST", f"/api/v1/captures/{session_id}/analyze")
