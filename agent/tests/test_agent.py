"""Agent unit tests: simulator contract, bundle format, spool, WS framing, FTP."""

import hashlib
import json
import socket
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from banknote_agent import bundle as bundle_mod
from banknote_agent import channels
from banknote_agent.agent import AgentConfig, ScannerAgent
from banknote_agent.device import SimulatedDevice, acquire_all
from banknote_agent.ftp import BundleFtpUploader
from banknote_agent.simulator import encode_png, pattern_image
from banknote_agent.wsclient import AgentWebSocket


def test_simulator_captures_all_seven_channels():
    device = SimulatedDevice()
    measurements = acquire_all(device)
    assert [m.channel for m in measurements] == list(channels.ALL_CHANNELS)
    for measurement in measurements:
        assert measurement.data
        assert measurement.calibration_id == "SIM-CAL-001"
        assert measurement.acquired_at.tzinfo is not None
        if measurement.channel in channels.NUMERIC_CHANNELS:
            assert measurement.values
            assert json.loads(measurement.data) == measurement.values
    magnetic = next(m for m in measurements if m.channel == channels.MAGNETIC)
    assert {"peak", "rms"} <= set(magnetic.values)
    thickness = next(m for m in measurements if m.channel == channels.THICKNESS)
    assert {"mean_um", "min_um", "max_um"} <= set(thickness.values)


def test_pattern_png_is_deterministic_and_valid():
    first = pattern_image(channels.UV, 3)
    second = pattern_image(channels.UV, 3)
    assert first == second
    assert pattern_image(channels.UV, 3) != pattern_image(channels.RGB_FRONT, 3)
    assert first[:8] == b"\x89PNG\r\n\x1a\n"
    raw = encode_png(2, 1, bytes([255, 0, 0, 0, 255, 0]))
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", raw[16:24]) == (2, 1)


def _capture_bundle(tmp_path):
    device = SimulatedDevice()
    measurements = acquire_all(device)
    return bundle_mod.write_bundle(
        tmp_path,
        device_serial=device.serial_number,
        device_model=device.model,
        adapter="SimulatedDevice",
        profile_key="BDT:500:2023",
        measurements=measurements,
    )


def test_bundle_layout_manifest_and_hashes(tmp_path):
    bundle = _capture_bundle(tmp_path)
    assert bundle.bundle_dir.parent.name == "new"
    manifest = json.loads((bundle.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == bundle_mod.BUNDLE_SCHEMA
    assert manifest["device"]["serial_number"] == "SIM-0001"
    for channel in channels.IMAGE_CHANNELS:
        entry = manifest["channels"][channel]
        data = (bundle.bundle_dir / entry["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert entry["file"].startswith("images/")
    numeric = json.loads((bundle.bundle_dir / "measurements.json").read_text(encoding="utf-8"))
    assert set(numeric) == set(channels.NUMERIC_CHANNELS)
    assert manifest["central"]["result"] is None
    # no staging leftovers
    assert not list((tmp_path / "new").glob("*.tmp-*"))


def test_mark_done_moves_and_records_receipt(tmp_path):
    bundle = _capture_bundle(tmp_path)
    done = bundle_mod.mark_done(
        tmp_path,
        bundle.session_id,
        {"session_id": "central-1", "decision_id": "dec-1", "result": "REVIEW"},
    )
    assert done.parent.name == "done"
    assert not bundle.bundle_dir.exists()
    manifest = json.loads((done / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["central"]["decision_id"] == "dec-1"
    assert bundle_mod.pending_bundles(tmp_path) == []


class _FakeCentral:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.calls: list[str] = []

    def start_session(self, profile_key):
        self.calls.append(f"start:{profile_key}")
        return "central-session-1"

    def upload_frame(self, session_id, channel, data, filename, content_type):
        self.calls.append(f"frame:{channel}")
        return {}

    def upload_measurement(self, session_id, channel, values, calibration_id):
        self.calls.append(f"measurement:{channel}")
        return {}

    def complete(self, session_id):
        self.calls.append("complete")
        return {}

    def analyze(self, session_id):
        self.calls.append("analyze")
        if self.fail_first:
            self.fail_first = False
            raise RuntimeError("central unreachable")
        return {"id": "dec-1", "result": "REVIEW", "evidence_score": 0.42}


def _agent(tmp_path, central):
    config = AgentConfig(
        central_url="http://127.0.0.1:8000",
        device_id="dev-1",
        device_key="key-1",
        operator_user="operator",
        operator_password="secret",
        data_dir=tmp_path,
        use_ws=False,
    )
    return ScannerAgent(SimulatedDevice(), config, central=central)


def test_agent_capture_analyze_happy_path(tmp_path):
    central = _FakeCentral()
    result = _agent(tmp_path, central).capture_and_analyze()
    assert result["ok"] is True
    assert result["result"] == "REVIEW"
    assert Path(result["bundle_dir"]).parent.name == "done"
    for channel in channels.IMAGE_CHANNELS:
        assert f"frame:{channel}" in central.calls
    for channel in channels.NUMERIC_CHANNELS:
        assert f"measurement:{channel}" in central.calls
    assert "complete" in central.calls and "analyze" in central.calls


def test_agent_failure_spools_then_retry_pending_succeeds(tmp_path):
    central = _FakeCentral(fail_first=True)
    agent = _agent(tmp_path, central)
    failed = agent.capture_and_analyze()
    assert failed["ok"] is False
    assert Path(failed["bundle_dir"]).parent.name == "new"
    assert len(bundle_mod.pending_bundles(tmp_path)) == 1

    retried = agent.retry_pending()
    assert retried[0]["ok"] is True
    assert retried[0]["result"] == "REVIEW"
    assert bundle_mod.pending_bundles(tmp_path) == []


class _FakeFtp:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.stored: dict[str, bytes] = {}

    def connect(self, host, port, timeout=None):
        self.calls.append(f"connect:{host}:{port}")

    def login(self, user, password):
        self.calls.append(f"login:{user}")

    def set_pasv(self, value):
        self.calls.append(f"pasv:{value}")

    def mkd(self, path):
        self.calls.append(f"mkd:{path}")

    def storbinary(self, command, handle):
        name = command.split(" ", 1)[1]
        self.calls.append(f"stor:{name}")
        self.stored[name] = handle.read()

    def rename(self, source, target):
        self.calls.append(f"rename:{source}->{target}")
        self.stored[target] = self.stored.pop(source)

    def quit(self):
        self.calls.append("quit")


def test_ftp_upload_uses_part_then_rename(tmp_path):
    bundle = _capture_bundle(tmp_path)
    fake = _FakeFtp()
    uploader = BundleFtpUploader(
        "ftp.example.test",
        user="agent",
        password="pw",
        remote_root="drops",
        ftp_factory=lambda: fake,
    )
    uploaded = uploader.upload_bundle(bundle.bundle_dir, "SIM-0001/" + bundle.session_id)
    assert uploaded
    for remote in uploaded:
        assert remote.endswith(".part") is False
        assert remote in fake.stored
    storages = [c for c in fake.calls if c.startswith("stor:")]
    assert storages and all(c.endswith(".part") for c in storages)
    renames = [c for c in fake.calls if c.startswith("rename:")]
    assert len(renames) == len(uploaded)


def _server_frame(opcode: int, payload: bytes) -> bytes:
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length <= 0xFFFF:
        header.append(126)
        header += struct.pack(">H", length)
    else:
        header.append(127)
        header += struct.pack(">Q", length)
    return bytes(header) + payload


def test_ws_recv_text_and_ping_pong_over_socketpair():
    client_sock, server_sock = socket.socketpair()
    ws = object.__new__(AgentWebSocket)
    ws._sock = client_sock
    ws._buffer = bytearray()

    server_sock.sendall(_server_frame(0x9, b"hi"))  # ping must trigger pong
    server_sock.sendall(_server_frame(0x1, b'{"type":"agent.pong"}'))
    assert ws.recv_text(timeout=5) == '{"type":"agent.pong"}'

    pong = server_sock.recv(65536)
    assert pong[0] & 0x0F == 0xA  # pong opcode
    assert pong[1] & 0x80  # client frames are masked

    server_sock.sendall(_server_frame(0x1, b'{"type":"decision.result"}'))
    assert ws.recv_text(timeout=5) == '{"type":"decision.result"}'
    client_sock.close()
    server_sock.close()
