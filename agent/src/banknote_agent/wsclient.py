"""Minimal RFC 6455 WebSocket client (stdlib socket, text frames).

Enough for the agent hub protocol: connect with device-key header, send
JSON text, receive JSON text with ping/pong handling. No TLS here — wrap
the socket with ssl in ``connect`` usage for wss:// URLs (supported).
"""

from __future__ import annotations

import base64
import os
import select
import socket
import ssl
import struct
from urllib.parse import urlparse


class ConnectionClosed(RuntimeError):
    pass


class AgentWebSocket:
    def __init__(self, url: str, *, device_id: str, device_key: str, timeout: float = 10.0) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
            raise ValueError(f"unsupported websocket url {url!r}")
        self._sock: socket.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.settimeout(timeout)
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        self._sock.connect((parsed.hostname, port))
        if parsed.scheme == "wss":
            self._sock = ssl.create_default_context().wrap_socket(
                self._sock, server_hostname=parsed.hostname
            )
        self._buffer = bytearray()
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        key = base64.b64encode(os.urandom(16)).decode()
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"X-Device-Id: {device_id}\r\n"
            f"X-Device-Key: {device_key}\r\n"
            "\r\n"
        )
        self._sock.sendall(handshake.encode())
        header_end = self._read_until(b"\r\n\r\n")
        status_line = header_end.split(b"\r\n", 1)[0].decode(errors="replace")
        if "101" not in status_line:
            self._sock.close()
            raise ConnectionClosed(f"websocket upgrade refused: {status_line}")

    # -- framing ---------------------------------------------------------
    def _read_exact(self, count: int) -> bytes:
        while len(self._buffer) < count:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionClosed("socket closed by peer")
            self._buffer.extend(chunk)
        result = bytes(self._buffer[:count])
        del self._buffer[:count]
        return result

    def _read_until(self, marker: bytes) -> bytes:
        while True:
            index = self._buffer.find(marker)
            if index >= 0:
                end = index + len(marker)
                result = bytes(self._buffer[:end])
                del self._buffer[:end]
                return result
            chunk = self._sock.recv(65536)
            if not chunk:
                raise ConnectionClosed("socket closed during handshake")
            self._buffer.extend(chunk)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header += struct.pack(">H", length)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", length)
        self._sock.sendall(bytes(header) + mask + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self, timeout: float = 5.0) -> str | None:
        """Return next text message, or None on timeout (best-effort drain)."""
        self._sock.settimeout(timeout)
        fragments = bytearray()
        started = False
        while True:
            try:
                first, second = self._read_exact(2)
            except TimeoutError:
                return None
            except OSError as exc:
                raise ConnectionClosed(str(exc)) from exc
            fin = bool(first & 0x80)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            length = second & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping -> pong, keep waiting for data
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x8:
                raise ConnectionClosed("websocket closed by server")
            if opcode in (0x1, 0x0):
                started = True
                fragments.extend(payload)
                if fin:
                    return fragments.decode("utf-8") if started else None
            # binary/other opcodes are ignored by this protocol

    def has_data(self, timeout: float = 0.0) -> bool:
        if self._buffer:
            return True
        readable, _, _ = select.select([self._sock], [], [], timeout)
        return bool(readable)

    def close(self) -> None:
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        finally:
            self._sock.close()
