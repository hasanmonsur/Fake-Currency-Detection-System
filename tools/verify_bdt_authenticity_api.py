"""Verify the deployed authenticity model through the live API.

Reads the trainer's ``split.json`` (exact note-folder split), takes held-out
notes from each class, uploads their six real views to
``POST /api/v1/decisions/analyze-multiview`` and compares the returned
``authenticity.multiview`` evidence against the known label. This exercises
the *deployed* path end to end: auth, encrypted evidence storage, signed
model runtime, pipeline aggregation and the decision engine.

Notes on interpretation:

* A single profile key is used for every note. Notes whose true denomination
  differs from that profile will show denomination evidence FAIL/INCONCLUSIVE
  and an escalated overall result; the authenticity evidence is still scored
  on its own. Folder names in JaalTaka do not encode denomination, so this
  script deliberately does not guess it.
* INCONCLUSIVE authenticity evidence counts as an abstention, reported
  separately as coverage rather than silently scored as an error or a success.

Usage (backend running, authenticity model active)::

    python tools/verify_bdt_authenticity_api.py \
        --bundle C:/Users/hasan/jaaltaka/bdt-auth-out \
        --dataset-root C:/Users/hasan/jaaltaka/JaalTaka \
        --count-per-class 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

CLASS_DIRS = {0: "real_notes", 1: "fake_notes"}
CLASS_NAMES = {0: "genuine", 1: "counterfeit"}


def login(client: httpx.Client, base: str, username: str, password: str) -> dict[str, str]:
    response = client.post(
        f"{base}/api/v1/auth/login", json={"username": username, "password": password}
    )
    response.raise_for_status()
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--bundle", type=Path, required=True, help="trainer output dir (split.json)"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--profile-key", default="BDT:500:2023")
    parser.add_argument("--count-per-class", type=int, default=4)
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="Admin123456!")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--include-flagged-duplicates",
        action="store_true",
        help="also test held-out notes flagged as near-duplicates of training notes",
    )
    args = parser.parse_args()

    split = json.loads((args.bundle / "split.json").read_text(encoding="utf-8"))
    flagged = set(split.get("heldout_flagged_as_train_duplicate", []))
    selected: list[tuple[int, str]] = []
    taken = {0: 0, 1: 0}
    for entry in split["heldout"]:
        label_text, note_name = entry.split(":", 1)
        label = int(label_text)
        if taken[label] >= args.count_per_class:
            continue
        if entry in flagged and not args.include_flagged_duplicates:
            continue
        selected.append((label, note_name))
        taken[label] += 1
    if not selected:
        raise SystemExit("no held-out notes selected (check --count-per-class / split.json)")

    results: list[dict] = []
    with httpx.Client(timeout=300) as client:
        headers = login(client, args.base_url, args.username, args.password)
        for label, note_name in selected:
            note_dir = args.dataset_root / CLASS_DIRS[label] / note_name
            images = sorted(note_dir.glob("*.jpg"))
            files = [("files", (path.name, path.read_bytes(), "image/jpeg")) for path in images]
            response = client.post(
                f"{args.base_url}/api/v1/decisions/analyze-multiview",
                params={"profile_key": args.profile_key},
                files=files,
                headers=headers,
            )
            row: dict = {
                "note": f"{label}:{note_name}",
                "true_label": CLASS_NAMES[label],
                "http_status": response.status_code,
            }
            if response.status_code == 201:
                body = response.json()
                evidence = next(
                    (
                        item
                        for item in body.get("evidence", [])
                        if item.get("feature_id") == "authenticity.multiview"
                    ),
                    None,
                )
                row["overall_result"] = body.get("result")
                row["authenticity_status"] = evidence.get("status") if evidence else None
                row["authenticity_detail"] = evidence.get("detail") if evidence else None
                metrics = (evidence or {}).get("metrics", {})
                row["mean_counterfeit"] = metrics.get("mean_counterfeit")
                row["max_counterfeit"] = metrics.get("max_counterfeit")
                row["model"] = metrics.get("model")
                status = row["authenticity_status"]
                row["predicted"] = (
                    "counterfeit"
                    if status == "FAIL"
                    else "genuine"
                    if status == "PASS"
                    else "abstain"
                )
            else:
                row["error"] = response.text[:500]
                row["predicted"] = "error"
            results.append(row)
            print(
                f"{row['note']:<18} true={row['true_label']:<11} "
                f"predicted={row['predicted']:<11} overall={row.get('overall_result')}"
            )

    decided = [row for row in results if row["predicted"] in ("genuine", "counterfeit")]
    correct = sum(1 for row in decided if row["predicted"] == row["true_label"])
    summary = {
        "selected": len(results),
        "decided": len(decided),
        "abstained": sum(1 for row in results if row["predicted"] == "abstain"),
        "errors": sum(1 for row in results if row["predicted"] == "error"),
        "decided_accuracy": (correct / len(decided)) if decided else None,
        "correct": correct,
        "profile_key": args.profile_key,
        "results": results,
    }
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("selected", "decided", "abstained", "errors", "decided_accuracy")
            },
            indent=2,
        )
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"report: {args.output}")
    return 0 if summary["errors"] == 0 and decided else 1


if __name__ == "__main__":
    raise SystemExit(main())
