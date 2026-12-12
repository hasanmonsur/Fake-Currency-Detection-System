"""Agent WebSocket hub: authenticated push of capture-session results."""

import cv2
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect
from test_api import bootstrap, login

CHANNELS = [
    "RGB_FRONT",
    "RGB_BACK",
    "UV",
    "INFRARED",
    "TRANSMITTED",
    "MAGNETIC",
    "THICKNESS",
]


def _tiny_png() -> bytes:
    ok, encoded = cv2.imencode(".png", np.zeros((32, 64, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def _enrol_agent_device(client):
    bootstrap(client)
    client.headers["Authorization"] = "Bearer " + login(client)["access_token"]
    response = client.post(
        "/api/v1/devices/",
        json={"name": "Agent WS scanner", "serial_number": "SN-AGENT-WS-1", "channels": CHANNELS},
    )
    assert response.status_code == 201, response.text
    device = response.json()
    return device["id"], device["key_hash"]


def test_agent_ws_hello_ping_and_unknown(client):
    device_id, api_key = _enrol_agent_device(client)
    with client.websocket_connect(
        f"/api/v1/agent/ws?device_id={device_id}&device_key={api_key}"
    ) as ws:
        connected = ws.receive_json()
        assert connected["type"] == "agent.connected"
        assert connected["device_id"] == device_id
        assert connected["serial_number"] == "SN-AGENT-WS-1"

        ws.send_json({"type": "agent.ping"})
        assert ws.receive_json()["type"] == "agent.pong"

        ws.send_json({"type": "agent.hello", "channels": CHANNELS})
        ack = ws.receive_json()
        assert ack["type"] == "agent.hello_ack"
        assert ack["channels"] == CHANNELS

        ws.send_json({"type": "nonsense"})
        assert ws.receive_json()["type"] == "error"


def test_agent_ws_rejects_bad_key(client):
    device_id, _api_key = _enrol_agent_device(client)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"/api/v1/agent/ws?device_id={device_id}&device_key=wrong-key"
        ):
            pass


def test_capture_analyze_pushes_decision_result(client):
    device_id, api_key = _enrol_agent_device(client)
    with client.websocket_connect(
        f"/api/v1/agent/ws?device_id={device_id}&device_key={api_key}"
    ) as ws:
        assert ws.receive_json()["type"] == "agent.connected"

        started = client.post(
            "/api/v1/captures/",
            json={"device_id": device_id, "profile_key": "BDT:500:2023"},
            headers={"X-Device-Key": api_key},
        )
        assert started.status_code == 201, started.text
        session_id = started.json()["id"]

        frame = client.post(
            f"/api/v1/captures/{session_id}/frames?channel=RGB_FRONT",
            files={"file": ("note.png", _tiny_png(), "image/png")},
        )
        assert frame.status_code == 201, frame.text

        completed = client.post(f"/api/v1/captures/{session_id}/complete")
        assert completed.status_code == 200, completed.text

        analyzed = client.post(f"/api/v1/captures/{session_id}/analyze")
        assert analyzed.status_code == 200, analyzed.text

        push = ws.receive_json()
        assert push["type"] == "decision.result"
        assert push["session_id"] == session_id
        assert push["decision"]["result"] == analyzed.json()["result"]
        assert push["decision"]["profile_key"] == "BDT:500:2023"
