"""Agent WebSocket hub for taka-scanner agents.

Edge agents (see ``AGENT_SOLUTION_PLAN.md``) connect here with their enrolled
device credentials and receive live ``decision.result`` messages after they
submit a completed capture session for analysis. The hub is best-effort: an
offline agent simply misses the push (its REST analyze response still carries
the result), so publishing must never fail the analysis path.

Protocol (JSON text frames):
  * on connect: server -> ``agent.connected``
  * agent -> ``agent.ping`` replies ``agent.pong``
  * agent -> ``agent.hello`` / ``agent.status`` are acknowledged
  * server -> ``decision.result`` after a capture-session analysis

Authentication mirrors the capture API: the per-device API key, supplied as
the ``X-Device-Key`` header (preferred) or ``device_key`` query parameter
(needed by clients that cannot set upgrade headers). Query-string secrets can
land in proxy logs, so production agents should prefer the header and TLS.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)


class AgentHub:
    """Live agent connections keyed by device id (one per device, latest wins)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connections: dict[str, tuple[asyncio.AbstractEventLoop, WebSocket]] = {}

    def register(self, device_id: str, websocket: WebSocket) -> None:
        with self._lock:
            self._connections[device_id] = (asyncio.get_running_loop(), websocket)

    def unregister(self, device_id: str, websocket: WebSocket) -> None:
        with self._lock:
            current = self._connections.get(device_id)
            if current is not None and current[1] is websocket:
                del self._connections[device_id]

    def is_connected(self, device_id: str) -> bool:
        with self._lock:
            return device_id in self._connections

    def publish(self, device_id: str, payload: dict[str, Any]) -> bool:
        """Send from any thread; False when the agent is not connected."""
        with self._lock:
            entry = self._connections.get(device_id)
        if entry is None:
            return False
        loop, websocket = entry
        try:
            asyncio.run_coroutine_threadsafe(websocket.send_json(payload), loop)
        except RuntimeError as exc:  # loop closed / transport gone
            logger.debug("agent hub publish to %s failed: %s", device_id, exc)
            return False
        return True


agent_hub = AgentHub()

router = APIRouter()


@router.websocket("/ws")
async def agent_websocket(
    websocket: WebSocket,
    device_id: str = Query(),
    device_key: str = Query(default=""),
) -> None:
    key = websocket.headers.get("x-device-key") or device_key
    # The HTTP dependency chain expects a Starlette Request, which a WebSocket
    # scope cannot supply; build the device service from app.state instead
    # (same session factory the HTTP providers use).
    from ...application.auth import DeviceService
    from ...infrastructure.db.uow import SqlUnitOfWork

    factory = websocket.app.state.session_factory
    service = DeviceService(
        uow_factory=lambda: SqlUnitOfWork(factory),
        settings=websocket.app.state.settings,
    )
    try:
        device = await run_in_threadpool(service.authenticate, device_id, key)
    except Exception:  # noqa: BLE001 - any auth failure closes identically
        await websocket.close(code=4401)
        return
    await websocket.accept()
    agent_hub.register(device.id, websocket)
    await websocket.send_json(
        {
            "type": "agent.connected",
            "device_id": device.id,
            "serial_number": device.serial_number,
            "status": str(device.status),
        }
    )
    try:
        while True:
            message = await websocket.receive_json()
            kind = message.get("type") if isinstance(message, dict) else None
            if kind == "agent.ping":
                await websocket.send_json({"type": "agent.pong"})
            elif kind == "agent.hello":
                await websocket.send_json(
                    {
                        "type": "agent.hello_ack",
                        "channels": list(message.get("channels", [])),
                    }
                )
            elif kind == "agent.status":
                await websocket.send_json(
                    {"type": "agent.status_ack", "status": message.get("status")}
                )
            else:
                await websocket.send_json(
                    {"type": "error", "detail": f"unknown message type {kind!r}"}
                )
    except WebSocketDisconnect:
        pass
    finally:
        agent_hub.unregister(device.id, websocket)
