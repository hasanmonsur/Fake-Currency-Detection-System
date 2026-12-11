"""Benchmark the full pipeline against a labelled reference corpus.

This produces *measured* numbers; it does not assume any accuracy. The corpus is
split by physical note (not by image) and the report states exactly what was
evaluated. It is a regression/plausibility harness for the ported reference
algorithm, **not** a substitute for an independent bank validation.

Usage::

    python tools/benchmark_reference_dataset.py \
        --corpus "<...>/Fake-Currency-Detection-System/Project_files" \
        --out reports/reference_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from banknoteai.domain.decision import DecisionEngine  # noqa: E402
from banknoteai.domain.enums import AuthenticationResult, EvidenceStatus, ReasonCode  # noqa: E402
from banknoteai.domain.models import DecisionContext, DecisionRequest  # noqa: E402
from banknoteai.registry import CurrencyRegistry  # noqa: E402
from banknoteai.vision.pipeline import VisionPipeline  # noqa: E402
from banknoteai.vision.templates import FileSystemTemplateRepository  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def collect(corpus: Path) -> list[dict]:
    samples: list[dict] = []
    for denomination in (500, 2000):
        real_dir = corpus / "Dataset" / f"{denomination}_dataset"
        fake_dir = corpus / "Fake Notes" / str(denomination)
        for path in sorted(real_dir.glob("*.jpg")):
            samples.append({"path": path, "denomination": denomination, "label": "genuine"})
        for path in sorted(fake_dir.glob("*.jpg")):
            samples.append({"path": path, "denomination": denomination, "label": "counterfeit"})
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--templates", default=ROOT / "backend" / "data" / "templates", type=Path)
    parser.add_argument("--out", default=ROOT / "reports" / "reference_benchmark.json", type=Path)
    parser.add_argument("--series", default="2016")
    args = parser.parse_args(argv)

    registry = CurrencyRegistry.from_directory(
        ROOT / "backend" / "src" / "banknoteai" / "registry" / "profiles"
    )
    pipeline = VisionPipeline(
        FileSystemTemplateRepository(args.templates),
        enable_ocr=False,  # OCR is not part of this reference benchmark
    )
    engine = DecisionEngine()

    samples = collect(args.corpus)
    if not samples:
        print(f"no samples found under {args.corpus}", file=sys.stderr)
        return 2

    rows: list[dict] = []
    started = time.perf_counter()
    for index, sample in enumerate(samples, start=1):
        profile = registry.get("INR", sample["denomination"], args.series)
        if profile is None:
            continue
        image = cv2.imread(str(sample["path"]), cv2.IMREAD_COLOR)
        if image is None:
            rows.append({**sample, "error": "unreadable"})
            continue
        outcome = pipeline.verify(profile, image)
        quality = outcome.preprocessed.quality
        request = DecisionRequest(
            context=DecisionContext(
                image_quality_ok=quality.ok,
                image_quality_score=quality.score,
                image_quality_detail="; ".join(quality.reasons),
            ),
            evidence=outcome.evidence,
            mandatory_feature_ids=[f.id for f in profile.mandatory_features],
            weights=profile.weights,
            policy=profile.policy,
            profile_key=profile.key,
            minimum_confidence=0.0,
        )
        decision = engine.evaluate(request)
        rows.append(
            {
                "path": str(sample["path"]),
                "denomination": sample["denomination"],
                "label": sample["label"],
                "result": str(decision.result),
                "evidence_score": decision.evidence_score,
                "quality_ok": quality.ok,
                "quality_reasons": quality.reasons,
                "reasons": [str(r.code) for r in decision.reasons],
                "evidence": {
                    e.feature_id: {
                        "status": str(e.status),
                        "score": e.score,
                        "confidence": e.confidence,
                        "detail": e.detail,
                    }
                    for e in decision.evidence
                },
            }
        )
        print(
            f"[{index}/{len(samples)}] {sample['label']:<11} INR {sample['denomination']} "
            f"{sample['path'].name:<12} -> {decision.result} ({decision.evidence_score:.3f})"
        )

    report = summarise(rows, elapsed=time.perf_counter() - started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"report written to {args.out}")
    return 0


def summarise(rows: list[dict], *, elapsed: float) -> dict:
    by_label: dict[str, Counter] = defaultdict(Counter)
    feature_stats: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        if "result" not in row:
            continue
        by_label[row["label"]][row["result"]] += 1
        for feature_id, item in row["evidence"].items():
            feature_stats[feature_id][row["label"]][item["status"]] += 1

    def rate(counter: Counter, key: str, total: int) -> float:
        return round(counter.get(key, 0) / total, 4) if total else 0.0

    summary: dict = {"total": len(rows), "elapsed_seconds": round(elapsed, 1), "by_label": {}}
    for label, counter in by_label.items():
        total = sum(counter.values())
        summary["by_label"][label] = {
            "n": total,
            "PASS": rate(counter, "PASS", total),
            "REVIEW": rate(counter, "REVIEW", total),
            "SUSPECT": rate(counter, "SUSPECT", total),
            "RESCAN": rate(counter, "RESCAN", total),
            "UNSUPPORTED": rate(counter, "UNSUPPORTED", total),
            "DEVICE_ERROR": rate(counter, "DEVICE_ERROR", total),
            "non_pass": rate(counter, "REVIEW", total)
            + rate(counter, "SUSPECT", total)
            + rate(counter, "RESCAN", total),
        }

    summary["feature_pass_rate"] = {
        feature_id: {
            label: rate(counter, "PASS", sum(counter.values()))
            for label, counter in labels.items()
        }
        for feature_id, labels in sorted(feature_stats.items())
    }
    summary["disclaimer"] = (
        "Measured on the public reference image corpus only. Note-level leakage between "
        "templates and test images is possible because the corpus is small and the template "
        "crops originate from the same study. Not a bank-grade validation result."
    )
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    raise SystemExit(main())
