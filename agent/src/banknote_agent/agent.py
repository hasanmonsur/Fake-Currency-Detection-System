"""Agent orchestrator: capture → bundle → central → WS → FTP → spool."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from . import bundle as bundle_mod
from . import channels
from .central import CentralClient
from .device import Measurement, acquire_all
from .ftp import BundleFtpUploader
from .wsclient import AgentWebSocket, ConnectionClosed


@dataclass
class AgentConfig:
    central_url: str
    device_id: str
    device_key: str
    operator_user: str
    operator_password: str
    profile_key: str = "BDT:500:2023"
    data_dir: Path = Path("data")
    use_ws: bool = True
    ws_drain_seconds: float = 3.0
    ftp: BundleFtpUploader | None = None
    ftp_remote_prefix: str = ""


class ScannerAgent:
    def __init__(
        self, device, config: AgentConfig, *, central: CentralClient | None = None
    ) -> None:
        self.device = device
        self.config = config
        self.central = central or CentralClient(
            config.central_url,
            operator_user=config.operator_user,
            operator_password=config.operator_password,
            device_id=config.device_id,
            device_key=config.device_key,
        )

    # -- websocket (best effort) -----------------------------------------
    def _open_ws(self) -> AgentWebSocket | None:
        if not self.config.use_ws:
            return None
        ws_url = (
            self.config.central_url.replace("http://", "ws://")
            .replace("https://", "wss://")
            .rstrip("/")
            + "/api/v1/agent/ws"
        )
        query = urlencode(
            {"device_id": self.config.device_id, "device_key": self.config.device_key}
        )
        ws_url = f"{ws_url}?{query}"
        try:
            ws = AgentWebSocket(
                ws_url, device_id=self.config.device_id, device_key=self.config.device_key
            )
            ws.send_text(
                json.dumps({"type": "agent.hello", "channels": sorted(self.device.channels)})
            )
            return ws
        except Exception:  # noqa: BLE001 - socket is optional; REST is authoritative
            return None

    def _drain_ws(self, ws: AgentWebSocket | None) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if ws is None:
            return messages
        deadline = time.monotonic() + self.config.ws_drain_seconds
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                text = ws.recv_text(timeout=remaining)
                if text is None:
                    break
                try:
                    messages.append(json.loads(text))
                except json.JSONDecodeError:
                    continue
        except ConnectionClosed:
            pass
        finally:
            ws.close()
        return messages

    # -- central submission ------------------------------------------------
    def _submit_to_central(self, measurements: list[Measurement]) -> dict[str, Any]:
        session_id = self.central.start_session(self.config.profile_key)
        for measurement in measurements:
            if measurement.channel in channels.NUMERIC_CHANNELS:
                values = measurement.values or json.loads(measurement.data.decode("utf-8"))
                self.central.upload_measurement(
                    session_id,
                    measurement.channel,
                    {str(k): float(v) for k, v in values.items()},
                    measurement.calibration_id,
                )
            else:
                extension = measurement.content_type.split("/")[-1].replace("jpeg", "jpg")
                self.central.upload_frame(
                    session_id,
                    measurement.channel,
                    measurement.data,
                    f"{measurement.channel}.{extension}",
                    measurement.content_type,
                )
        self.central.complete(session_id)
        decision = self.central.analyze(session_id)
        return {
            "session_id": session_id,
            "decision_id": decision.get("id"),
            "result": decision.get("result"),
            "evidence_score": decision.get("evidence_score"),
            "decision": decision,
        }

    # -- main flows ----------------------------------------------------------
    def capture_and_analyze(self) -> dict[str, Any]:
        measurements = acquire_all(self.device)
        bundle = bundle_mod.write_bundle(
            self.config.data_dir,
            device_serial=self.device.serial_number,
            device_model=self.device.model,
            adapter=type(self.device).__name__,
            profile_key=self.config.profile_key,
            measurements=measurements,
        )
        ws = self._open_ws()
        receipt: dict[str, Any] = {}
        try:
            receipt = self._submit_to_central(measurements)
        except Exception as exc:  # noqa: BLE001 - bundle stays spooled for retry
            ws_messages = self._drain_ws(ws)
            return {
                "ok": False,
                "bundle_dir": str(bundle.bundle_dir),
                "session_id": bundle.session_id,
                "error": str(exc),
                "ws_messages": ws_messages,
            }
        ws_messages = self._drain_ws(ws)
        receipt_for_manifest = {
            "session_id": receipt.get("session_id"),
            "decision_id": receipt.get("decision_id"),
            "result": receipt.get("result"),
        }
        done_dir = bundle_mod.mark_done(
            self.config.data_dir, bundle.session_id, receipt_for_manifest
        )
        ftp_uploaded: list[str] = []
        ftp_error: str | None = None
        if self.config.ftp is not None:
            remote = (
                f"{self.config.ftp_remote_prefix}/{self.device.serial_number}/{bundle.session_id}"
                if self.config.ftp_remote_prefix
                else f"{self.device.serial_number}/{bundle.session_id}"
            )
            try:
                ftp_uploaded = self.config.ftp.upload_bundle(done_dir, remote)
            except Exception as exc:  # noqa: BLE001 - archival failure must not undo analysis
                ftp_error = str(exc)
        return {
            "ok": True,
            "bundle_dir": str(done_dir),
            "session_id": bundle.session_id,
            "central_session_id": receipt.get("session_id"),
            "decision_id": receipt.get("decision_id"),
            "result": receipt.get("result"),
            "evidence_score": receipt.get("evidence_score"),
            "ws_messages": ws_messages,
            "ftp_uploaded": ftp_uploaded,
            "ftp_error": ftp_error,
        }

    def retry_pending(self) -> list[dict[str, Any]]:
        """Re-submit every spooled bundle in ``new/`` that failed earlier."""
        results: list[dict[str, Any]] = []
        for bundle_dir in bundle_mod.pending_bundles(self.config.data_dir):
            manifest, measurements = bundle_mod.load_pending_measurements(bundle_dir)
            session_id = str(manifest["session_id"])
            try:
                receipt = self._submit_to_central(measurements)
            except Exception as exc:  # noqa: BLE001 - keep spooling, report per bundle
                results.append({"ok": False, "session_id": session_id, "error": str(exc)})
                continue
            done_dir = bundle_mod.mark_done(
                self.config.data_dir,
                session_id,
                {
                    "session_id": receipt.get("session_id"),
                    "decision_id": receipt.get("decision_id"),
                    "result": receipt.get("result"),
                },
            )
            results.append(
                {
                    "ok": True,
                    "session_id": session_id,
                    "bundle_dir": str(done_dir),
                    "result": receipt.get("result"),
                }
            )
        return results
