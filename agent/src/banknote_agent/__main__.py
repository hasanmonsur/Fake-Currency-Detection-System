"""CLI: python -m banknote_agent [--once] [--count N] [--retry-pending]."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .agent import AgentConfig, ScannerAgent
from .device import SdkStubDevice, SimulatedDevice
from .ftp import BundleFtpUploader


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="banknote-agent", description=__doc__)
    parser.add_argument("--device", choices=["simulated", "sdk-stub"], default="simulated")
    parser.add_argument("--serial-number", default=_env("BNAI_AGENT_SERIAL_NUMBER", "SIM-0001"))
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=None,
        help="optional real photos to replay for RGB channels (simulated device)",
    )
    parser.add_argument(
        "--central-url", default=_env("BNAI_AGENT_CENTRAL_URL", "http://127.0.0.1:8000")
    )
    parser.add_argument("--device-id", default=_env("BNAI_AGENT_DEVICE_ID"))
    parser.add_argument("--device-key", default=_env("BNAI_AGENT_DEVICE_KEY"))
    parser.add_argument("--operator-user", default=_env("BNAI_AGENT_OPERATOR_USER", "admin"))
    parser.add_argument("--operator-password", default=_env("BNAI_AGENT_OPERATOR_PASSWORD"))
    parser.add_argument("--profile-key", default=_env("BNAI_AGENT_PROFILE_KEY", "BDT:500:2023"))
    parser.add_argument("--data-dir", type=Path, default=Path(_env("BNAI_AGENT_DATA_DIR", "data")))
    parser.add_argument("--count", type=int, default=1, help="captures to run (default 1)")
    parser.add_argument("--retry-pending", action="store_true", help="re-submit spooled bundles")
    parser.add_argument("--no-ws", action="store_true")
    parser.add_argument("--ftp-host", default=_env("BNAI_AGENT_FTP_HOST"))
    parser.add_argument(
        "--ftp-port", type=int, default=int(_env("BNAI_AGENT_FTP_PORT", "21") or 21)
    )
    parser.add_argument("--ftp-user", default=_env("BNAI_AGENT_FTP_USER", "anonymous"))
    parser.add_argument("--ftp-password", default=_env("BNAI_AGENT_FTP_PASSWORD"))
    parser.add_argument("--ftp-dir", default=_env("BNAI_AGENT_FTP_DIR"))
    args = parser.parse_args(argv)

    if args.device == "simulated":
        device = SimulatedDevice(serial_number=args.serial_number, fixture_dir=args.fixtures_dir)
    else:
        device = SdkStubDevice(serial_number=args.serial_number)

    ftp_uploader = None
    if args.ftp_host:
        ftp_uploader = BundleFtpUploader(
            args.ftp_host,
            port=args.ftp_port,
            user=args.ftp_user,
            password=args.ftp_password,
            remote_root=args.ftp_dir,
        )
    config = AgentConfig(
        central_url=args.central_url,
        device_id=args.device_id,
        device_key=args.device_key,
        operator_user=args.operator_user,
        operator_password=args.operator_password,
        profile_key=args.profile_key,
        data_dir=args.data_dir,
        use_ws=not args.no_ws,
        ftp=ftp_uploader,
    )
    agent = ScannerAgent(device, config)

    if args.retry_pending:
        results = agent.retry_pending()
        print(json.dumps(results, indent=2))
        return 0 if all(r["ok"] for r in results) else 1

    failures = 0
    for _ in range(max(args.count, 1)):
        result = agent.capture_and_analyze()
        print(json.dumps(result, indent=2, default=str))
        if not result["ok"]:
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
