"""Vision verification pipeline.

The pipeline turns a RGB capture plus a :class:`CurrencyProfile` into a tuple of
:class:`Evidence`. It is deliberately conservative:

* a missing template bundle -> ``UNAVAILABLE``
* a feature that cannot be located -> ``INCONCLUSIVE``
* a located feature that does not match -> ``FAIL``
* only a real measurement can ever produce ``PASS``

Every failure mode is captured as evidence with a human-readable detail string so
that a supervisor can audit *why* the engine escalated.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from ..domain.enums import CaptureChannel, EvidenceKind, EvidenceStatus
from ..domain.models import CurrencyProfile, Evidence, FeatureSpec, Region
from .alignment import MatchResult, TemplateMatcher, best_of
from .bleed_lines import count_bleed_lines
from .preprocess import ImagePreprocessor, PreprocessedImage
from .serial import estimate_panel_characters, read_serial

logger = logging.getLogger(__name__)


def _band_conformance(value: float, low: float, high: float) -> float:
    """Map a measured value to 1.0 at the band centre, 0.0 at/outside the edge."""
    center = (low + high) / 2.0
    half_span = max((high - low) / 2.0, 1e-6)
    return 1.0 - min(abs(value - center) / half_span, 1.0)


class ClassifierRuntime(Protocol):
    """Optional denomination/series classifier (ONNX-backed in production)."""

    name: str

    def classify(self, image_bgr: np.ndarray) -> dict[str, float] | None: ...


class AnomalyRuntime(Protocol):
    name: str

    def score(self, image_bgr: np.ndarray) -> float | None:
        """Return an anomaly score in [0, 1]; higher means more abnormal."""


class AuthenticityRuntime(Protocol):
    """Per-view genuine/counterfeit classifier; the pipeline aggregates views."""

    name: str

    def classify(self, image_bgr: np.ndarray) -> dict[str, float] | None:
        """Return label -> probability (``genuine``/``counterfeit``) for one view."""


@dataclass(slots=True)
class VisionOutcome:
    evidence: list[Evidence]
    preprocessed: PreprocessedImage
    elapsed_ms: int

    def by_id(self) -> dict[str, Evidence]:
        return {e.feature_id: e for e in self.evidence}


class VisionPipeline:
    def __init__(
        self,
        templates,
        *,
        preprocessor: ImagePreprocessor | None = None,
        matcher: TemplateMatcher | None = None,
        classifier: ClassifierRuntime | None = None,
        anomaly: AnomalyRuntime | None = None,
        authenticity: AuthenticityRuntime | None = None,
        enable_ocr: bool = True,
    ) -> None:
        self.templates = templates
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.matcher = matcher or TemplateMatcher()
        self.classifier = classifier
        self.anomaly = anomaly
        self.authenticity = authenticity
        self.enable_ocr = enable_ocr

    # ------------------------------------------------------------------
    def verify(
        self,
        profile: CurrencyProfile,
        image_bgr: np.ndarray,
        *,
        channel_images: dict[CaptureChannel, np.ndarray] | None = None,
        measurements: dict[CaptureChannel, dict[str, float]] | None = None,
        views: list[np.ndarray] | None = None,
    ) -> VisionOutcome:
        started = time.perf_counter()
        processed = self.preprocessor.process(image_bgr, canonical_size=profile.canonical_size)
        channel_images = channel_images or {}
        measurements = measurements or {}

        evidence: list[Evidence] = []
        for feature in profile.features:
            t0 = time.perf_counter()
            try:
                item = self._verify_feature(
                    profile, feature, processed, channel_images, measurements, views
                )
            except Exception as exc:
                logger.exception("verifier %s crashed", feature.id)
                item = self._evidence(
                    feature,
                    EvidenceStatus.INCONCLUSIVE,
                    f"verifier error: {type(exc).__name__}",
                    metrics={"error": str(exc)},
                )
            if item.duration_ms is None:
                item = replace(item, duration_ms=int((time.perf_counter() - t0) * 1000))
            evidence.append(item)

        return VisionOutcome(
            evidence=evidence,
            preprocessed=processed,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    # ------------------------------------------------------------------
    def _verify_feature(
        self,
        profile: CurrencyProfile,
        feature: FeatureSpec,
        processed: PreprocessedImage,
        channel_images: dict[CaptureChannel, np.ndarray],
        measurements: dict[CaptureChannel, dict[str, float]],
        views: list[np.ndarray] | None,
    ) -> Evidence:
        # Numeric sensor channels (magnetic/thickness) are measurements, not images.
        if feature.kind in (EvidenceKind.MAGNETIC, EvidenceKind.THICKNESS):
            return self._verify_numeric(feature, measurements)

        active = processed
        if feature.channel != CaptureChannel.RGB_FRONT:
            channel_image = channel_images.get(feature.channel)
            if channel_image is None:
                return self._evidence(
                    feature,
                    EvidenceStatus.UNAVAILABLE,
                    f"no {feature.channel} frame was captured for this session; "
                    "RGB evidence cannot substitute for another physical channel",
                    metrics={"channel": str(feature.channel)},
                )
            if feature.kind in (
                EvidenceKind.CLASSIFIER,
                EvidenceKind.ANOMALY,
                EvidenceKind.AUTHENTICITY,
            ):
                return self._evidence(
                    feature,
                    EvidenceStatus.UNAVAILABLE,
                    f"{feature.kind} models operate on the RGB front capture in this deployment",
                    metrics={"channel": str(feature.channel)},
                )
            active = self.preprocessor.process(channel_image, canonical_size=profile.canonical_size)

        match feature.kind:
            case EvidenceKind.TEMPLATE_MATCH:
                return self._verify_template(profile, feature, active)
            case EvidenceKind.BLEED_LINES:
                return self._verify_bleed_lines(profile, feature, active)
            case EvidenceKind.SERIAL_PANEL:
                return self._verify_serial_panel(feature, active)
            case EvidenceKind.SERIAL_FORMAT:
                return self._verify_serial_format(feature, active)
            case EvidenceKind.CLASSIFIER:
                return self._verify_classifier(profile, feature, active)
            case EvidenceKind.ANOMALY:
                return self._verify_anomaly(feature, active)
            case EvidenceKind.AUTHENTICITY:
                return self._verify_authenticity(profile, feature, views)
            case _:
                return self._evidence(
                    feature,
                    EvidenceStatus.UNAVAILABLE,
                    f"no verifier is configured for {feature.kind}",
                )

    # ------------------------------------------------------------------
    def _verify_numeric(
        self, feature: FeatureSpec, measurements: dict[CaptureChannel, dict[str, float]]
    ) -> Evidence:
        """Range-check a numeric sensor measurement against the profile's expected band.

        The band and field come from the signed-off profile; without either the
        verifier abstains (INCONCLUSIVE/UNAVAILABLE) instead of guessing.
        """
        params = feature.params
        data = measurements.get(feature.channel)
        if data is None:
            return self._evidence(
                feature,
                EvidenceStatus.UNAVAILABLE,
                f"no {feature.channel} measurement was supplied for this session",
                metrics={"channel": str(feature.channel)},
            )
        field = str(params.get("field", "value"))
        if field not in data:
            return self._evidence(
                feature,
                EvidenceStatus.INCONCLUSIVE,
                f"{feature.channel} measurement has no '{field}' field",
                metrics={"channel": str(feature.channel), "available_fields": sorted(data)},
            )
        low = params.get("min_value")
        high = params.get("max_value")
        if low is None and high is None:
            return self._evidence(
                feature,
                EvidenceStatus.INCONCLUSIVE,
                f"profile declares no expected range for {feature.kind} field '{field}'",
                metrics={"channel": str(feature.channel), "field": field, "value": data[field]},
            )
        value = float(data[field])
        unit = str(params.get("unit", ""))
        passed = (low is None or value >= float(low)) and (high is None or value <= float(high))
        band = f"[{low}, {high}] {unit}".strip()
        return self._evidence(
            feature,
            EvidenceStatus.PASS if passed else EvidenceStatus.FAIL,
            f"{feature.channel} {field}={value:g} {unit} (expected {band})".strip(),
            score=1.0 if passed else 0.0,
            confidence=1.0,
            metrics={
                "channel": str(feature.channel),
                "field": field,
                "value": value,
                "min_value": low,
                "max_value": high,
                "unit": unit,
            },
        )

    # ------------------------------------------------------------------
    def _verify_template(
        self, profile: CurrencyProfile, feature: FeatureSpec, processed: PreprocessedImage
    ) -> Evidence:
        params = feature.params
        templates = self.templates.load(profile.template_bundle, feature.id)
        if not templates:
            return self._evidence(
                feature,
                EvidenceStatus.UNAVAILABLE,
                f"reference templates for '{feature.id}' are not installed "
                f"(bundle '{profile.template_bundle}')",
                metrics={"templates": 0},
            )

        search_region = params.get("search_region")
        area_limits = (
            (int(params["min_area"]), int(params["max_area"]))
            if "min_area" in params and "max_area" in params
            else None
        )
        min_avg = float(params.get("min_avg_ssim", 0.4))
        max_override = float(params.get("max_ssim_override", 0.79))

        results: list[MatchResult] = []
        for template in templates:
            results.append(
                self.matcher.match(
                    template,
                    processed.blurred,
                    search_region=tuple(search_region) if search_region else None,
                    area_limits=area_limits,
                )
            )

        located = [r for r in results if r.found and r.score is not None]
        if not located:
            reasons = {r.reason for r in results}
            return self._evidence(
                feature,
                EvidenceStatus.INCONCLUSIVE,
                "none of the reference templates could be located in the expected region",
                confidence=0.2,
                metrics={"templates": len(templates), "rejection_reasons": sorted(reasons)},
            )

        scores = [float(r.score) for r in located]
        average = round(sum(scores) / len(scores), 6)
        maximum = round(max(scores), 6)
        passed = average >= min_avg or maximum >= max_override
        best = best_of(located)
        confidence = 0.0
        if best is not None and best.matches:
            confidence = min(1.0, best.matches / 30.0) * min(
                1.0, max(best.inliers, 1) / best.matches
            )

        return self._evidence(
            feature,
            EvidenceStatus.PASS if passed else EvidenceStatus.FAIL,
            (
                f"template similarity avg={average:.3f} max={maximum:.3f} "
                f"(threshold avg>={min_avg:.2f} or max>={max_override:.2f})"
            ),
            score=average,
            confidence=confidence,
            metrics={
                "average_ssim": average,
                "maximum_ssim": maximum,
                "template_scores": [round(s, 6) for s in scores],
                "templates": len(templates),
                "located": len(located),
                "best_bbox": list(best.bbox) if best and best.bbox else None,
                "best_area": best.area if best else None,
                "best_matches": best.matches if best else None,
                "min_avg_ssim": min_avg,
                "max_ssim_override": max_override,
            },
        )

    # ------------------------------------------------------------------
    def _verify_bleed_lines(
        self, profile: CurrencyProfile, feature: FeatureSpec, processed: PreprocessedImage
    ) -> Evidence:
        region = self._region(feature, processed, profile)
        expected = feature.params.get("expected", [0.0, 10.0])
        result = count_bleed_lines(
            region,
            expected=(float(expected[0]), float(expected[1])),
            threshold=int(feature.params.get("threshold", 130)),
            max_per_column=int(feature.params.get("max_per_column", 10)),
            min_valid_columns=int(feature.params.get("min_valid_columns", 8)),
        )
        if not result.conclusive:
            return self._evidence(
                feature,
                EvidenceStatus.INCONCLUSIVE,
                f"only {result.valid_columns}/{result.total_columns} usable columns; "
                "margin could not be evaluated",
                confidence=result.confidence,
                metrics={**result.detail, "density": result.density},
            )
        return self._evidence(
            feature,
            EvidenceStatus.PASS if result.ok else EvidenceStatus.FAIL,
            f"bleed-line density {result.density:.2f} "
            f"(expected {result.expected_min:.2f}-{result.expected_max:.2f})",
            score=_band_conformance(result.density, result.expected_min, result.expected_max),
            confidence=result.confidence,
            metrics={
                "density": result.density,
                "expected_min": result.expected_min,
                "expected_max": result.expected_max,
                "valid_columns": result.valid_columns,
                "total_columns": result.total_columns,
                **result.detail,
            },
        )

    # ------------------------------------------------------------------
    def _verify_serial_panel(self, feature: FeatureSpec, processed: PreprocessedImage) -> Evidence:
        x0, y0, x1, y1 = self._region_bounds(feature, processed)
        if x1 <= x0 or y1 <= y0:
            return self._evidence(
                feature, EvidenceStatus.UNAVAILABLE, "serial panel lies outside the canonical frame"
            )
        panel_gray = processed.gray[y0:y1, x0:x1]
        panel_bgr = processed.blurred[y0:y1, x0:x1]
        expected = int(feature.params.get("expected_chars", 9))
        threshold_range = tuple(feature.params.get("threshold_range", [95, 155, 5]))
        result = estimate_panel_characters(
            panel_gray,
            panel_bgr,
            expected_chars=expected,
            threshold_range=threshold_range,  # type: ignore[arg-type]
            min_area=int(feature.params.get("min_area", 150)),
            min_height=int(feature.params.get("min_height", 17)),
            bottom_margin=int(feature.params.get("bottom_margin", 40)),
        )
        confidence = 1.0 - min(abs(result.best_char_count - expected) / max(expected, 1), 1.0)
        metrics = {
            "expected_chars": expected,
            "best_char_count": result.best_char_count,
            "attempts": len(result.attempts),
            "attempt_char_counts": [a["char_count"] for a in result.attempts],
        }
        if self.enable_ocr:
            ocr = read_serial(
                panel_bgr,
                pattern=feature.params.get("serial_pattern"),
            )
            if ocr is not None:
                metrics["ocr"] = {
                    "text": ocr.text,
                    "confidence": ocr.confidence,
                    "format_ok": ocr.format_ok,
                }
        return self._evidence(
            feature,
            EvidenceStatus.PASS if result.ok else EvidenceStatus.FAIL,
            f"{result.best_char_count} character-sized glyphs detected (expected {expected})",
            score=min(1.0, result.best_char_count / max(expected, 1)),
            confidence=confidence,
            metrics=metrics,
        )

    # ------------------------------------------------------------------
    def _verify_serial_format(self, feature: FeatureSpec, processed: PreprocessedImage) -> Evidence:
        if not self.enable_ocr:
            return self._evidence(feature, EvidenceStatus.UNAVAILABLE, "OCR is disabled")
        x0, y0, x1, y1 = self._region_bounds(feature, processed)
        panel = processed.blurred[y0:y1, x0:x1]
        if panel.size == 0:
            return self._evidence(feature, EvidenceStatus.UNAVAILABLE, "serial panel out of frame")
        ocr = read_serial(panel, pattern=feature.params.get("serial_pattern"))
        if ocr is None:
            return self._evidence(
                feature,
                EvidenceStatus.UNAVAILABLE,
                "OCR engine is not installed on this node",
            )
        if not ocr.text or (ocr.confidence or 0) < float(
            feature.params.get("min_confidence", 0.55)
        ):
            return self._evidence(
                feature,
                EvidenceStatus.INCONCLUSIVE,
                "serial number could not be read with sufficient confidence",
                confidence=ocr.confidence,
                metrics={"text": ocr.text},
            )
        if ocr.format_ok:
            return self._evidence(
                feature,
                EvidenceStatus.PASS,
                f"serial '{ocr.text}' matches format {feature.params.get('serial_pattern')}",
                score=ocr.confidence,
                confidence=ocr.confidence,
                metrics={"text": ocr.text, "format_ok": True},
            )
        # A confident misread is only a failure when the OCR read itself is
        # trustworthy; otherwise the text is unusable and the evidence stays
        # inconclusive instead of accusing a genuine note.
        fail_confidence = float(feature.params.get("fail_confidence", 0.85))
        if (ocr.confidence or 0.0) < fail_confidence:
            return self._evidence(
                feature,
                EvidenceStatus.INCONCLUSIVE,
                f"serial read '{ocr.text}' does not match the format but OCR confidence "
                f"{ocr.confidence:.2f} is below {fail_confidence:.2f}",
                confidence=ocr.confidence,
                metrics={"text": ocr.text, "format_ok": False},
            )
        return self._evidence(
            feature,
            EvidenceStatus.FAIL,
            f"serial '{ocr.text}' does not match format {feature.params.get('serial_pattern')}",
            score=ocr.confidence,
            confidence=ocr.confidence,
            metrics={"text": ocr.text, "format_ok": False},
        )

    # ------------------------------------------------------------------
    def _verify_classifier(
        self, profile: CurrencyProfile, feature: FeatureSpec, processed: PreprocessedImage
    ) -> Evidence:
        if self.classifier is None:
            return self._evidence(
                feature, EvidenceStatus.UNAVAILABLE, "no denomination classifier is deployed"
            )
        prediction = self.classifier.classify(processed.bgr)
        if not prediction:
            return self._evidence(
                feature, EvidenceStatus.UNAVAILABLE, "classifier returned no prediction"
            )
        config = getattr(self.classifier, "config", {}) or {}
        if config.get("task") == "denomination":
            # Multi-denomination classifier: labels are bare denominations.
            candidates = (
                str(profile.denomination),
                f"{profile.code}_{profile.denomination}",
                f"{profile.code}_{profile.denomination}_{profile.series}",
            )
            expected_label = next(
                (c for c in candidates if c in prediction), str(profile.denomination)
            )
        else:
            expected_label = f"{profile.code}_{profile.denomination}_{profile.series}"
        confidence = float(prediction.get(expected_label, 0.0))
        top_label = max(prediction, key=prediction.get)
        top_score = float(prediction[top_label])
        threshold = float(feature.params.get("min_confidence", 0.6))
        passed = top_label == expected_label and top_score >= threshold
        status = EvidenceStatus.PASS if passed else EvidenceStatus.FAIL
        if top_score < threshold or expected_label not in prediction:
            status = EvidenceStatus.INCONCLUSIVE
        return self._evidence(
            feature,
            status,
            f"classifier predicted {top_label} ({top_score:.3f}); expected {expected_label}",
            score=confidence,
            confidence=top_score,
            metrics={"prediction": prediction, "model": self.classifier.name},
        )

    # ------------------------------------------------------------------
    def _verify_anomaly(self, feature: FeatureSpec, processed: PreprocessedImage) -> Evidence:
        if self.anomaly is None:
            return self._evidence(
                feature,
                EvidenceStatus.UNAVAILABLE,
                "no anomaly-detection model is deployed for this profile",
            )
        score = self.anomaly.score(processed.bgr)
        if score is None:
            return self._evidence(
                feature, EvidenceStatus.UNAVAILABLE, "anomaly model did not return a score"
            )
        threshold = float(feature.params.get("max_anomaly_score", 0.6))
        return self._evidence(
            feature,
            EvidenceStatus.INCONCLUSIVE,
            f"experimental anomaly score {score:.3f} (threshold <= {threshold:.2f}); "
            "calibrated decision uncertainty has not been validated",
            score=1.0 - min(max(score, 0.0), 1.0),
            confidence=None,
            metrics={"anomaly_score": score, "threshold": threshold, "model": self.anomaly.name},
        )

    # ------------------------------------------------------------------
    def _verify_authenticity(
        self, profile: CurrencyProfile, feature: FeatureSpec, views: list[np.ndarray] | None
    ) -> Evidence:
        """Aggregate a per-view genuine/counterfeit model across captured views.

        The model scores one security-feature view at a time; screening uses the
        mean counterfeit probability plus the maximum single-view probability so
        one strongly counterfeit view cannot be averaged away. Thresholds are
        profile data, not code.
        """
        if self.authenticity is None:
            return self._evidence(
                feature,
                EvidenceStatus.UNAVAILABLE,
                "no authenticity (genuine/counterfeit) model is deployed",
            )
        covered = getattr(self.authenticity, "denominations", None)
        if covered and profile.denomination not in covered:
            return self._evidence(
                feature,
                EvidenceStatus.UNAVAILABLE,
                f"the deployed authenticity model covers denominations "
                f"{sorted(covered)}; it abstains on {profile.denomination}",
                metrics={
                    "denomination": profile.denomination,
                    "model_denominations": sorted(covered),
                },
            )
        if not views:
            return self._evidence(
                feature,
                EvidenceStatus.UNAVAILABLE,
                "authenticity requires a multi-view capture; the single-image path "
                "cannot substitute for security-feature views",
                metrics={"views": 0},
            )
        params = feature.params
        min_views = int(params.get("min_views", 1))
        if len(views) < min_views:
            return self._evidence(
                feature,
                EvidenceStatus.INCONCLUSIVE,
                f"only {len(views)} view(s) captured; this profile requires at least "
                f"{min_views} security-feature views",
                metrics={"views": len(views), "min_views": min_views},
            )
        per_view: list[float] = []
        for view in views:
            prediction = self.authenticity.classify(view)
            if not prediction:
                return self._evidence(
                    feature, EvidenceStatus.UNAVAILABLE, "authenticity model returned no prediction"
                )
            per_view.append(float(prediction.get("counterfeit", 0.0)))
        mean_counterfeit = sum(per_view) / len(per_view)
        max_counterfeit = max(per_view)
        min_counterfeit = min(per_view)
        counterfeit_threshold = float(params.get("counterfeit_threshold", 0.80))
        genuine_threshold = float(params.get("genuine_threshold", 0.20))
        genuine_max_view = float(params.get("genuine_max_view", 0.40))
        if mean_counterfeit >= counterfeit_threshold:
            status = EvidenceStatus.FAIL
            verdict = "counterfeit indication"
        elif mean_counterfeit <= genuine_threshold and max_counterfeit <= genuine_max_view:
            status = EvidenceStatus.PASS
            verdict = "no counterfeit indication"
        else:
            status = EvidenceStatus.INCONCLUSIVE
            verdict = "inconclusive"
        return self._evidence(
            feature,
            status,
            f"{verdict}: {len(views)}-view mean counterfeit probability "
            f"{mean_counterfeit:.3f} (per-view {min_counterfeit:.3f}-{max_counterfeit:.3f}; "
            f"counterfeit>={counterfeit_threshold:.2f}, genuine<={genuine_threshold:.2f})",
            score=1.0 - mean_counterfeit,
            confidence=max(mean_counterfeit, 1.0 - mean_counterfeit),
            metrics={
                "views": len(views),
                "per_view_counterfeit": [round(p, 6) for p in per_view],
                "mean_counterfeit": round(mean_counterfeit, 6),
                "max_counterfeit": round(max_counterfeit, 6),
                "min_counterfeit": round(min_counterfeit, 6),
                "counterfeit_threshold": counterfeit_threshold,
                "genuine_threshold": genuine_threshold,
                "model": self.authenticity.name,
            },
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _region_bounds(
        feature: FeatureSpec, processed: PreprocessedImage
    ) -> tuple[int, int, int, int]:
        region = feature.region or Region(0, 0, processed.gray.shape[1], processed.gray.shape[0])
        h, w = processed.gray.shape[:2]
        return (
            min(region.x0, w),
            min(region.y0, h),
            min(region.x1, w),
            min(region.y1, h),
        )

    def _region(
        self, feature: FeatureSpec, processed: PreprocessedImage, profile: CurrencyProfile
    ) -> np.ndarray:
        x0, y0, x1, y1 = self._region_bounds(feature, processed)
        return processed.blurred[y0:y1, x0:x1]

    @staticmethod
    def _evidence(
        feature: FeatureSpec,
        status: EvidenceStatus,
        detail: str,
        *,
        score: float | None = None,
        confidence: float | None = None,
        metrics: dict | None = None,
        evidence_ref: str | None = None,
    ) -> Evidence:
        return Evidence(
            feature_id=feature.id,
            kind=feature.kind,
            status=status,
            label=feature.label,
            score=None if score is None else round(float(min(max(score, 0.0), 1.0)), 6),
            confidence=None
            if confidence is None
            else round(float(min(max(confidence, 0.0), 1.0)), 6),
            detail=detail,
            metrics=metrics or {},
            evidence_ref=evidence_ref,
        )
