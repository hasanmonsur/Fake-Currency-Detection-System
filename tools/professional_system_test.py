"""Professional end-to-end system test over a folder of note images.

For every image in ``--dir`` this exercises the real stack over HTTP:
health check -> OCR read (all engines, consensus lines, serial candidates,
denomination suggestions) -> full analyze pipeline (evidence + decision) ->
audit-chain verification. Writes a JSON report and prints a summary table.

These fixture images are unlabeled: the test verifies system behaviour
(transport, OCR quality indicators, evidence completeness, fail-closed
decisions, audit integrity), never authenticity.

Usage (from repository root, services running)::

    python tools/professional_system_test.py --dir D:/FAKE-nOTE/taka-images
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import httpx

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def _timed(fn):
    started = time.perf_counter()
    result = fn()
    return result, round((time.perf_counter() - started) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default=os.environ.get("BNAI_TEST_USER", "admin"))
    parser.add_argument("--password", default=os.environ.get("BNAI_TEST_PASSWORD", "Admin123456!"))
    parser.add_argument("--profile-key", default="INR:500:2016")
    parser.add_argument("--out", type=Path, default=Path("reports/PROFESSIONAL_TEST.json"))
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base_url, timeout=600)
    checks: dict[str, bool] = {}

    health = client.get("/health")
    health_body = health.json() if health.status_code == 200 else {}
    checks["health_ok"] = health.status_code == 200 and health_body.get("database") == "ok"
    print(f"health: {health.status_code} database={health_body.get('database')}")

    login = client.post(
        "/api/v1/auth/login", json={"username": args.username, "password": args.password}
    )
    checks["admin_login"] = login.status_code == 200
    if not checks["admin_login"]:
        print(f"login failed: {login.status_code} {login.text[:200]}", file=sys.stderr)
        return 2
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    files = sorted(
        p for p in args.dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        print(f"no images under {args.dir}", file=sys.stderr)
        return 2

    image_results = []
    ocr_all_ok = True
    analyze_all_ok = True
    no_pass_invariant = True

    for path in files:
        data = path.read_bytes()
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        entry: dict = {
            "file": path.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "width": int(image.shape[1]) if image is not None else None,
            "height": int(image.shape[0]) if image is not None else None,
        }

        ocr_response, ocr_ms = _timed(
            lambda: client.post(
                "/api/v1/ocr/read",
                files={"file": (path.name, data, CONTENT_TYPES[path.suffix.lower()])},
                headers=headers,
            )
        )
        ocr_body = ocr_response.json() if ocr_response.status_code == 200 else {}
        entry["ocr"] = {
            "status": ocr_response.status_code,
            "latency_ms": ocr_ms,
            "engine": ocr_body.get("engine"),
            "lines": [
                {
                    "text": line.get("text", ""),
                    "engine": line.get("engine", ""),
                    "confidence": line.get("confidence"),
                    "agreement": line.get("agreement"),
                }
                for line in ocr_body.get("lines", [])
            ],
            "serial_candidates": ocr_body.get("serial_candidates", []),
            "denominations": ocr_body.get("denominations", []),
        }
        ocr_ok = ocr_response.status_code == 200 and bool(ocr_body.get("lines"))
        ocr_all_ok = ocr_all_ok and ocr_ok

        analyzed, analyze_ms = _timed(
            lambda: client.post(
                f"/api/v1/decisions/analyze?profile_key={args.profile_key}",
                files={"file": (path.name, data, CONTENT_TYPES[path.suffix.lower()])},
                headers=headers,
            )
        )
        body = analyzed.json() if analyzed.status_code in (200, 201) else {}
        feature_statuses = {
            item.get("feature_id"): item.get("status") for item in body.get("evidence", [])
        }
        entry["analysis"] = {
            "status": analyzed.status_code,
            "latency_ms": analyze_ms,
            "result": body.get("result"),
            "evidence_score": body.get("evidence_score"),
            "reasons": [r.get("code") for r in body.get("reasons", [])],
            "feature_statuses": feature_statuses,
            "classifier": next(
                (i.get("detail") for i in body.get("evidence", []) if i.get("kind") == "CLASSIFIER"),
                None,
            ),
            "anomaly": next(
                (i.get("detail") for i in body.get("evidence", []) if i.get("kind") == "ANOMALY"),
                None,
            ),
        }
        analyze_ok = analyzed.status_code == 201 and body.get("result") is not None
        analyze_all_ok = analyze_all_ok and analyze_ok
        if body.get("result") == "PASS":
            no_pass_invariant = False

        image_results.append(entry)
        print(
            f"{path.name[:38]:<38} {entry['width']}x{entry['height']} "
            f"OCR[{entry['ocr']['engine']}] lines={len(entry['ocr']['lines'])} "
            f"serial={entry['ocr']['serial_candidates']} "
            f"-> {entry['analysis']['result']} ({analyze_ms} ms)"
        )

    verify = client.get("/api/v1/audit/verify", headers=headers)
    audit_ok = verify.status_code == 200 and verify.json().get("ok") is True
    checks["ocr_all_images"] = ocr_all_ok
    checks["analyze_all_images"] = analyze_all_ok
    checks["no_pass_in_screening_mode"] = no_pass_invariant
    checks["audit_chain_intact"] = audit_ok

    report = {
        "scope": "End-to-end system behaviour test on unlabeled fixture images (no authenticity labels)",
        "base_url": args.base_url,
        "profile_tested": args.profile_key,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "images": image_results,
        "limitations": [
            "Fixtures are unlabeled web images without provenance; no detection accuracy is measurable",
            "Screening mode never issues PASS by design (commercial authentication not qualified)",
            "Denomination/serial expectations in the task description are operator observations, not ground truth labels",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"checks": checks, "all_passed": report["all_checks_passed"], "report": str(args.out)}, indent=2))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
