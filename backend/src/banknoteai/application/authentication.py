"""Authentication use case: capture -> vision evidence -> decision -> audit -> outbox."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import cv2
import numpy as np

from ..domain.decision import DecisionEngine
from ..domain.enums import (
    AuthenticationResult,
    CaptureChannel,
    DeviceStatus,
    ReasonCode,
    Severity,
)
from ..domain.errors import NotAuthorizedError, PolicyViolation
from ..domain.models import (
    Decision,
    DecisionContext,
    DecisionRequest,
    Evidence,
    Reason,
)
from ..infrastructure.db.models import DecisionRecord
from ..infrastructure.security.rbac import Permission, has_permission
from .ports import (
    EvidenceStorePort,
    ProfileProviderPort,
    UnitOfWork,
    VisionPipelinePort,
)

UowFactory = Callable[[], UnitOfWork]

logger = logging.getLogger(__name__)

REVIEW_OUTCOMES = {
    "CONFIRMED_GENUINE",
    "CONFIRMED_COUNTERFEIT",
    "ESCALATED_TO_BRANCH",
    "RETURNED_FOR_RESCAN",
}


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _json_safe(payload: Any) -> Any:
    """Round-trip through JSON so numpy scalars never reach a JSON column."""
    return json.loads(json.dumps(payload, default=str))


class AuthenticationService:
    def __init__(
        self,
        uow_factory: UowFactory,
        profiles: ProfileProviderPort,
        pipeline: VisionPipelinePort,
        evidence_store: EvidenceStorePort,
        *,
        min_confidence: float = 0.0,
        engine: DecisionEngine | None = None,
        max_upload_bytes: int = 25 * 1024 * 1024,
        allowed_image_types: Sequence[str] = (
            "image/jpeg",
            "image/png",
            "image/webp",
            "image/tiff",
        ),
        alerts: Any = None,
    ) -> None:
        self.uow_factory = uow_factory
        self.profiles = profiles
        self.pipeline = pipeline
        self.evidence_store = evidence_store
        self.min_confidence = min_confidence
        self.engine = engine or DecisionEngine()
        self.max_upload_bytes = max_upload_bytes
        self.allowed_image_types = set(allowed_image_types)
        self.alerts = alerts

    # ------------------------------------------------------------------
    def analyze_session(self, *, session_id: str, actor: Any) -> tuple[DecisionRecord, Decision]:
        with self.uow_factory() as uow:
            capture = uow.sessions.get(session_id)
            if capture is None:
                raise PolicyViolation("unknown capture session")
            if capture.status != "CAPTURED":
                raise PolicyViolation("capture must be completed before analysis")
            if capture.operator_id != actor.id and actor.role not in ("ADMIN", "SERVICE"):
                raise NotAuthorizedError("session belongs to another operator")
            frames = list(uow.frames.for_session(session_id))
            device_status = DeviceStatus.OFFLINE
            if capture.device_id:
                device = uow.devices.get(capture.device_id)
                if device is not None:
                    device_status = DeviceStatus(device.status)

        profile = self.profiles.get(capture.profile_key) if capture.profile_key else None

        rgb = next((f for f in frames if f.channel == CaptureChannel.RGB_FRONT.value), None)
        quality: dict[str, Any] = {}
        evidence: list[Evidence] = []

        if profile is not None:
            channel_images: dict[CaptureChannel, Any] = {}
            measurements: dict[CaptureChannel, dict[str, float]] = {}
            for frame in frames:
                if frame.channel == CaptureChannel.RGB_FRONT.value:
                    continue
                try:
                    channel = CaptureChannel(frame.channel)
                except ValueError:
                    continue
                stored = self.evidence_store.get(frame.storage_key, expected_sha256=frame.sha256)
                if frame.content_type == "application/json":
                    parsed = _parse_measurement(stored)
                    if parsed is not None:
                        measurements[channel] = parsed
                else:
                    channel_images[channel] = _decode_image(stored)
            if rgb is not None:
                data = self.evidence_store.get(rgb.storage_key, expected_sha256=rgb.sha256)
                image = _decode_image(data)
                outcome = self.pipeline.verify(
                    profile, image, channel_images=channel_images, measurements=measurements
                )
                evidence = outcome.evidence
                quality = outcome.preprocessed.quality.to_dict()
            elif channel_images or measurements:
                # No RGB front frame: image verifiers cannot run, but channel
                # evidence is still evaluated (and gates will RESCAN by policy).
                outcome = self.pipeline.verify(
                    profile,
                    np.zeros(
                        (profile.canonical_size[1], profile.canonical_size[0], 3), dtype=np.uint8
                    ),
                    channel_images=channel_images,
                    measurements=measurements,
                )
                evidence = outcome.evidence
                quality = outcome.preprocessed.quality.to_dict()
            context = self._context(profile, frames, device_status, quality, rgb is not None)
            decision = self.engine.evaluate(
                DecisionRequest(
                    context=context,
                    evidence=evidence,
                    mandatory_feature_ids=[f.id for f in profile.mandatory_features],
                    weights=profile.weights,
                    policy=profile.policy,
                    profile_key=profile.key,
                    minimum_confidence=self.min_confidence,
                )
            )
        else:
            context = DecisionContext(
                authentication_authorized=False,
                device_status=device_status,
                currency_supported=False,
                unsupported_reason=(
                    f"currency profile {capture.profile_key or 'UNKNOWN'} "
                    "is not in the approved registry"
                ),
            )
            decision = self._unsupported_decision(capture.profile_key, quality)

        record = self._persist(
            decision=decision,
            context=context,
            profile=profile,
            profile_key=capture.profile_key or "UNKNOWN",
            actor=actor,
            device_id=capture.device_id,
            session_id=session_id,
            evidence_refs=[f.storage_key for f in frames],
            image_sha256=rgb.sha256 if rgb else None,
            quality=quality,
        )
        return record, decision

    # ------------------------------------------------------------------
    def analyze_upload(
        self,
        *,
        profile_key: str,
        image_bytes: bytes,
        content_type: str,
        actor: Any,
        device_id: str | None = None,
        routing_info: dict[str, Any] | None = None,
    ) -> tuple[DecisionRecord, Decision]:
        if not image_bytes or len(image_bytes) > self.max_upload_bytes:
            raise PolicyViolation("image size outside permitted range")
        if content_type not in self.allowed_image_types:
            raise PolicyViolation("unsupported image type")
        image = _decode_image(image_bytes)
        profile = self.profiles.get(profile_key)
        stored = self.evidence_store.put(image_bytes, content_type=content_type)
        with self.uow_factory() as uow:
            if uow.evidence_objects.by_sha(stored.sha256) is None:
                from ..infrastructure.db.models import EvidenceObject

                uow.evidence_objects.add(
                    EvidenceObject(
                        sha256=stored.sha256,
                        storage_key=stored.storage_key,
                        content_type=stored.content_type,
                        size_bytes=stored.size_bytes,
                        encrypted=stored.encrypted,
                    )
                )
            uow.commit()
        quality: dict[str, Any] = {}
        evidence: list[Evidence] = []
        if profile is not None:
            outcome = self.pipeline.verify(profile, image)
            evidence = outcome.evidence
            quality = outcome.preprocessed.quality.to_dict()
            context = DecisionContext(
                authentication_authorized=False,
                image_quality_ok=outcome.preprocessed.quality.ok,
                image_quality_score=outcome.preprocessed.quality.score,
                image_quality_detail="; ".join(outcome.preprocessed.quality.reasons),
                acquisition_complete=all(
                    c == CaptureChannel.RGB_FRONT for c in profile.required_channels
                ),
                missing_channels=tuple(
                    c for c in profile.required_channels if c != CaptureChannel.RGB_FRONT
                ),
                routing=dict(routing_info or {}),
            )
            decision = self.engine.evaluate(
                DecisionRequest(
                    context=context,
                    evidence=evidence,
                    mandatory_feature_ids=[f.id for f in profile.mandatory_features],
                    weights=profile.weights,
                    policy=profile.policy,
                    profile_key=profile.key,
                    minimum_confidence=self.min_confidence,
                )
            )
        else:
            context = DecisionContext(
                authentication_authorized=False,
                device_status=DeviceStatus.OFFLINE,
                currency_supported=False,
                unsupported_reason=f"currency profile {profile_key} is not in the approved registry",
                routing=dict(routing_info or {}),
            )
            decision = self._unsupported_decision(profile_key, quality)

        record = self._persist(
            decision=decision,
            context=context,
            profile=profile,
            profile_key=profile_key,
            actor=actor,
            device_id=device_id,
            session_id=None,
            evidence_refs=[stored.storage_key],
            image_sha256=stored.sha256,
            quality=quality,
        )
        return record, decision

    # ------------------------------------------------------------------
    def analyze_multiview(
        self,
        *,
        profile_key: str,
        views: Sequence[tuple[bytes, str]],
        actor: Any,
        device_id: str | None = None,
        routing_info: dict[str, Any] | None = None,
    ) -> tuple[DecisionRecord, Decision]:
        """Analyze a note from several security-feature views (1-6 images).

        This is the only path that can evaluate an ``AUTHENTICITY`` feature: the
        single-image analyze path deliberately leaves it UNAVAILABLE because a
        whole-note photo is not interchangeable with the close-up views the
        authenticity model was trained on.
        """
        if not views:
            raise PolicyViolation("at least one view is required")
        if len(views) > 6:
            raise PolicyViolation("at most six views may be submitted per note")
        decoded: list[np.ndarray] = []
        stored_all = []
        for data, content_type in views:
            if not data or len(data) > self.max_upload_bytes:
                raise PolicyViolation("image size outside permitted range")
            if content_type not in self.allowed_image_types:
                raise PolicyViolation("unsupported image type")
            decoded.append(_decode_image(data))
            stored_all.append(self.evidence_store.put(data, content_type=content_type))
        profile = self.profiles.get(profile_key)
        with self.uow_factory() as uow:
            from ..infrastructure.db.models import EvidenceObject

            for stored in stored_all:
                if uow.evidence_objects.by_sha(stored.sha256) is None:
                    uow.evidence_objects.add(
                        EvidenceObject(
                            sha256=stored.sha256,
                            storage_key=stored.storage_key,
                            content_type=stored.content_type,
                            size_bytes=stored.size_bytes,
                            encrypted=stored.encrypted,
                        )
                    )
            uow.commit()

        quality = _multiview_quality(decoded)
        evidence: list[Evidence] = []
        if profile is not None:
            outcome = self.pipeline.verify(profile, decoded[0], views=decoded)
            evidence = outcome.evidence
            context = DecisionContext(
                authentication_authorized=False,
                image_quality_ok=bool(quality["ok"]),
                image_quality_score=quality["score"],
                image_quality_detail="; ".join(quality["reasons"])
                or f"{len(decoded)} views captured",
                acquisition_complete=True,
                routing=dict(routing_info or {}),
            )
            decision = self.engine.evaluate(
                DecisionRequest(
                    context=context,
                    evidence=evidence,
                    mandatory_feature_ids=[f.id for f in profile.mandatory_features],
                    weights=profile.weights,
                    policy=profile.policy,
                    profile_key=profile.key,
                    minimum_confidence=self.min_confidence,
                )
            )
        else:
            context = DecisionContext(
                authentication_authorized=False,
                device_status=DeviceStatus.OFFLINE,
                currency_supported=False,
                unsupported_reason=f"currency profile {profile_key} is not in the approved registry",
                routing=dict(routing_info or {}),
            )
            decision = self._unsupported_decision(profile_key, quality)

        record = self._persist(
            decision=decision,
            context=context,
            profile=profile,
            profile_key=profile_key,
            actor=actor,
            device_id=device_id,
            session_id=None,
            evidence_refs=[stored.storage_key for stored in stored_all],
            image_sha256=stored_all[0].sha256,
            quality=quality,
        )
        return record, decision

    # ------------------------------------------------------------------
    def _context(
        self,
        profile,
        frames: Sequence[Any],
        device_status: DeviceStatus,
        quality: dict[str, Any],
        has_rgb: bool,
    ) -> DecisionContext:
        if profile is None:
            return DecisionContext(
                device_status=device_status,
                currency_supported=False,
                unsupported_reason="currency profile is not present in the approved registry",
            )
        present = {f.channel for f in frames}
        required = {str(c) for c in profile.required_channels}
        missing = tuple(CaptureChannel(c) for c in sorted(required - present))
        return DecisionContext(
            authentication_authorized=False,
            device_status=device_status,
            currency_supported=True,
            image_quality_ok=bool(quality.get("ok", False)) if has_rgb else False,
            image_quality_score=quality.get("score"),
            image_quality_detail=(
                "; ".join(quality.get("reasons", [])) if has_rgb else "no RGB frame was captured"
            ),
            acquisition_complete=not missing,
            missing_channels=missing,
        )

    def _unsupported_decision(self, profile_key: str | None, quality: dict[str, Any]) -> Decision:
        return Decision(
            result=AuthenticationResult.UNSUPPORTED,
            evidence_score=0.0,
            reasons=(
                Reason(
                    ReasonCode.UNSUPPORTED_CURRENCY,
                    f"currency profile {profile_key or 'UNKNOWN'} is not in the approved registry",
                    Severity.MEDIUM,
                ),
            ),
            evidence=(),
            policy_version="n/a",
            profile_key=profile_key,
        )

    # ------------------------------------------------------------------
    def _persist(
        self,
        *,
        decision: Decision,
        context: DecisionContext,
        profile,
        profile_key: str,
        actor: Any,
        device_id: str | None,
        session_id: str | None,
        evidence_refs: list[str],
        image_sha256: str | None,
        quality: dict[str, Any],
    ) -> DecisionRecord:
        with self.uow_factory() as uow:
            if session_id:
                capture_row = uow.sessions.get(session_id)
                if capture_row is None or capture_row.status != "CAPTURED":
                    raise PolicyViolation("capture is no longer available for analysis")
                uow.sessions.commit(capture_row, status="ANALYSED")
            record = uow.decisions.add(
                DecisionRecord(
                    session_id=session_id,
                    device_id=device_id,
                    operator_id=actor.id,
                    profile_key=profile_key,
                    profile_version=profile.profile_version if profile else "n/a",
                    result=str(decision.result),
                    evidence_score=decision.evidence_score,
                    policy_version=decision.policy_version,
                    reasons=_json_safe([r.to_dict() for r in decision.reasons]),
                    evidence=_json_safe([e.to_dict() for e in decision.evidence]),
                    quality=_json_safe(quality),
                    context=_json_safe(context.to_dict()),
                    evidence_refs=list(evidence_refs),
                    image_sha256=image_sha256,
                )
            )
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="decision.created",
                resource_type="decision",
                resource_id=record.id,
                payload={
                    "result": str(decision.result),
                    "evidence_score": decision.evidence_score,
                    "profile_key": profile_key,
                    "policy_version": decision.policy_version,
                    "reasons": [str(r.code) for r in decision.reasons],
                    "evidence_status": {e.feature_id: str(e.status) for e in decision.evidence},
                    "image_sha256": image_sha256,
                },
            )
            uow.outbox.add(
                aggregate_type="decision",
                aggregate_id=record.id,
                idempotency_key=f"decision:{record.id}",
                payload={
                    "type": "decision.created",
                    "decision_id": record.id,
                    "session_id": session_id,
                    "device_id": device_id,
                    "profile_key": profile_key,
                    "profile_version": record.profile_version,
                    "result": str(decision.result),
                    "evidence_score": decision.evidence_score,
                    "policy_version": decision.policy_version,
                    "reasons": [r.to_dict() for r in decision.reasons],
                    "evidence": [e.to_dict() for e in decision.evidence],
                    "context": context.to_dict(),
                    "image_sha256": image_sha256,
                    "occurred_at": _utcnow().isoformat(),
                },
            )
            uow.commit()
            notify_args = (record.id, str(decision.result), device_id, profile_key)
        if self.alerts is not None:
            try:
                self.alerts.evaluate(
                    decision_id=notify_args[0],
                    result=notify_args[1],
                    device_id=notify_args[2],
                    profile_key=notify_args[3],
                )
            except Exception:  # noqa: BLE001 - alerts must never fail a decision
                logger.exception("alert evaluation failed for decision %s", notify_args[0])
        return record

    # ------------------------------------------------------------------
    def get_decision(self, decision_id: str, actor: Any) -> DecisionRecord:
        with self.uow_factory() as uow:
            record = uow.decisions.get(decision_id)
            if record is None:
                raise PolicyViolation("decision not found")
            if (
                not has_permission(actor.role, Permission.DECISION_READ_ALL)
                and record.operator_id != actor.id
            ):
                raise NotAuthorizedError("operators may only read their own decisions")
            return record

    # ------------------------------------------------------------------
    def build_decision_report(
        self,
        *,
        actor: Any,
        from_at: datetime | None = None,
        to_at: datetime | None = None,
        result: str | None = None,
        profile_key: str | None = None,
        device_id: str | None = None,
        limit: int = 1000,
    ) -> dict[str, Any]:
        """Filtered decisions report with aggregate counts (audited)."""
        from collections import Counter

        def _aware(value: datetime) -> datetime:
            return value if value.tzinfo is not None else value.replace(tzinfo=UTC)

        filters = {
            "from": from_at.isoformat() if from_at else None,
            "to": to_at.isoformat() if to_at else None,
            "result": result,
            "profile_key": profile_key,
            "device_id": device_id,
        }
        with self.uow_factory() as uow:
            records = list(
                uow.decisions.list(
                    result=result,
                    profile_key=profile_key,
                    device_id=device_id,
                    since=from_at,
                    limit=min(max(limit, 1), 5000),
                )
            )
            if to_at is not None:
                boundary = _aware(to_at)
                records = [
                    r
                    for r in records
                    if r.created_at is not None and _aware(r.created_at) <= boundary
                ]
            counts_by_result = dict(Counter(r.result for r in records))
            counts_by_profile = dict(Counter(r.profile_key for r in records))
            counts_by_device = dict(Counter(r.device_id or "manual" for r in records))
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="report.decisions_generated",
                resource_type="report",
                resource_id=None,
                payload={"total": len(records), "filters": filters},
            )
            uow.commit()
            return {
                "generated_at": _utcnow(),
                "filters": filters,
                "total": len(records),
                "counts_by_result": counts_by_result,
                "counts_by_profile": counts_by_profile,
                "counts_by_device": counts_by_device,
                "records": records,
            }

    # ------------------------------------------------------------------
    def daily_denomination_counts(self, *, actor: Any, day) -> dict[str, Any]:
        """Per-denomination note counts + face value for one UTC day (audited).

        Denomination per note: OCR-detected denomination from routing
        context when present, else the denomination of its profile key.
        """
        from collections import Counter

        def _aware(value: datetime) -> datetime:
            return value if value.tzinfo is not None else value.replace(tzinfo=UTC)

        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        end = start + timedelta(days=1)
        with self.uow_factory() as uow:
            records = [
                r
                for r in uow.decisions.list(since=start, limit=10000)
                if r.created_at is not None and start <= _aware(r.created_at) < end
            ]
            counts: Counter = Counter()
            for record in records:
                routing = (record.context or {}).get("routing") or {}
                denom = routing.get("detected_denomination")
                if not isinstance(denom, int) or isinstance(denom, bool):
                    denom = None
                    parts = (record.profile_key or "").split(":")
                    if len(parts) == 3:
                        try:
                            denom = int(parts[1])
                        except ValueError:
                            denom = None
                counts[denom] += 1
            rows = [
                {
                    "denomination": denom,
                    "count": count,
                    "value": denom * count if denom is not None else 0,
                }
                for denom, count in sorted(
                    counts.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)
                )
            ]
            total_value = sum(row["value"] for row in rows)
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="report.denomination_counts_generated",
                resource_type="report",
                resource_id=None,
                payload={
                    "date": day.isoformat(),
                    "total_notes": len(records),
                    "total_value": total_value,
                },
            )
            uow.commit()
            return {
                "date": day.isoformat(),
                "total_notes": len(records),
                "total_value": total_value,
                "rows": rows,
            }

    # ------------------------------------------------------------------
    def replay_decision(self, *, decision_id: str, actor: Any) -> dict[str, Any]:
        """Re-run the deterministic engine over the persisted evidence/context.

        Replay never rewrites the stored decision. A mismatch is reported, not
        hidden: it means the profile/policy changed since capture, the stored
        bytes were altered, or the engine changed. Decisions persisted before
        context snapshots existed are reported as not replayable rather than
        guessed at.
        """
        record = self.get_decision(decision_id, actor)
        stored_reasons = [str(r.get("code", "")) for r in record.reasons or []]
        base: dict[str, Any] = {
            "decision_id": record.id,
            "stored_result": record.result,
            "stored_evidence_score": record.evidence_score,
            "stored_reason_codes": stored_reasons,
            "policy_version": record.policy_version,
            "profile_key": record.profile_key,
            "profile_version": record.profile_version,
        }
        if not record.context:
            return {
                **base,
                "replayable": False,
                "matches": None,
                "detail": (
                    "decision predates persisted decision context; exact replay unavailable"
                ),
            }

        profile = self.profiles.get(record.profile_key)
        policy_drift = bool(
            profile is not None and profile.policy.policy_version != record.policy_version
        )
        profile_drift = bool(
            profile is not None and profile.profile_version != record.profile_version
        )
        if profile is None:
            replayed_result = (
                AuthenticationResult.UNSUPPORTED
                if record.result == AuthenticationResult.UNSUPPORTED.value
                else None
            )
            matches = replayed_result is not None
            result = {
                **base,
                "replayable": matches,
                "matches": matches,
                "replayed_result": str(replayed_result) if replayed_result else None,
                "replayed_evidence_score": record.evidence_score if matches else None,
                "replayed_reason_codes": stored_reasons if matches else [],
                "policy_drift": False,
                "profile_drift": False,
                "detail": (
                    "profile is no longer in the registry; only the unsupported outcome replays"
                ),
            }
        else:
            evidence = [Evidence.from_dict(item) for item in record.evidence or []]
            replayed = self.engine.evaluate(
                DecisionRequest(
                    context=DecisionContext.from_dict(record.context),
                    evidence=evidence,
                    mandatory_feature_ids=[f.id for f in profile.mandatory_features],
                    weights=profile.weights,
                    policy=profile.policy,
                    profile_key=record.profile_key,
                    minimum_confidence=self.min_confidence,
                )
            )
            replayed_codes = [str(c) for c in replayed.reason_codes()]
            matches = (
                str(replayed.result) == record.result
                and replayed.evidence_score == record.evidence_score
                and replayed_codes == stored_reasons
            )
            result = {
                **base,
                "replayable": True,
                "matches": matches,
                "replayed_result": str(replayed.result),
                "replayed_evidence_score": replayed.evidence_score,
                "replayed_reason_codes": replayed_codes,
                "policy_drift": policy_drift,
                "profile_drift": profile_drift,
                "detail": "replayed from persisted evidence and decision context",
            }

        with self.uow_factory() as uow:
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="decision.replayed",
                resource_type="decision",
                resource_id=record.id,
                payload={
                    "matches": result["matches"],
                    "replayable": result["replayable"],
                    "stored_result": record.result,
                    "replayed_result": result.get("replayed_result"),
                    "policy_drift": result.get("policy_drift", False),
                    "profile_drift": result.get("profile_drift", False),
                },
            )
            uow.commit()
        return result

    def get_decision_image(self, decision_id: str, actor: Any) -> tuple[bytes, str]:
        """Return the retained note image for a decision (ownership-checked)."""
        record = self.get_decision(decision_id, actor)
        if not record.image_sha256:
            raise PolicyViolation("decision has no retained image")
        with self.uow_factory() as uow:
            evidence_object = uow.evidence_objects.by_sha(record.image_sha256)
            if evidence_object is not None:
                data = self.evidence_store.get(
                    evidence_object.storage_key, expected_sha256=evidence_object.sha256
                )
                return data, evidence_object.content_type
        # Legacy decisions (pre evidence-object registration on the upload
        # path): the store is content-addressed, so the key derives from the digest.
        derived_key = f"{record.image_sha256[:2]}/{record.image_sha256}.bin"
        try:
            data = self.evidence_store.get(derived_key, expected_sha256=record.image_sha256)
        except (FileNotFoundError, OSError) as exc:
            raise PolicyViolation("decision image evidence is missing") from exc
        return data, _sniff_content_type(data)

    def list_decisions(
        self,
        actor: Any,
        *,
        result: str | None = None,
        profile_key: str | None = None,
        device_id: str | None = None,
        since: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[DecisionRecord]:
        operator_id = None if has_permission(actor.role, Permission.DECISION_READ_ALL) else actor.id
        with self.uow_factory() as uow:
            return uow.decisions.list(
                result=result,
                profile_key=profile_key,
                operator_id=operator_id,
                device_id=device_id,
                since=since,
                limit=limit,
                offset=offset,
            )

    def dashboard(self) -> dict[str, Any]:
        from datetime import timedelta

        since = _utcnow() - timedelta(hours=24)
        with self.uow_factory() as uow:
            return {
                "window": "24h",
                "counts": uow.decisions.counts_by_result(since=since),
                "pending_sync": uow.outbox.pending_count(),
            }


class ReviewService:
    """Supervisor disposition of escalated decisions.

    The original decision is never rewritten: the review outcome is stored
    alongside it so the audit trail keeps both the machine recommendation and the
    human disposition.
    """

    def __init__(self, uow_factory: UowFactory) -> None:
        self.uow_factory = uow_factory

    def review(
        self,
        *,
        decision_id: str,
        reviewer: Any,
        outcome: str,
        comment: str,
    ) -> DecisionRecord:
        if reviewer.role not in ("SUPERVISOR", "ADMIN"):
            raise NotAuthorizedError("only supervisors may review escalated decisions")
        if outcome not in REVIEW_OUTCOMES:
            raise PolicyViolation(
                f"invalid review outcome {outcome!r}; expected one of {sorted(REVIEW_OUTCOMES)}"
            )
        if len(comment.strip()) < 5:
            raise PolicyViolation("a review comment of at least 5 characters is required")

        with self.uow_factory() as uow:
            record = uow.decisions.get(decision_id)
            if record is None:
                raise PolicyViolation("decision not found")
            if record.result not in (AuthenticationResult.REVIEW, AuthenticationResult.SUSPECT):
                raise PolicyViolation(
                    f"decision with result {record.result} does not require review"
                )
            if record.reviewed_at is not None:
                raise PolicyViolation("decision has already been reviewed")
            uow.decisions.review(
                record,
                reviewer_id=reviewer.id,
                outcome=outcome,
                comment=comment.strip(),
            )
            uow.audit.append(
                actor=reviewer.username,
                actor_role=reviewer.role,
                action="decision.reviewed",
                resource_type="decision",
                resource_id=record.id,
                payload={
                    "outcome": outcome,
                    "comment": comment.strip(),
                    "machine_result": record.result,
                },
            )
            uow.outbox.add(
                aggregate_type="decision",
                aggregate_id=record.id,
                idempotency_key=f"decision-review:{record.id}",
                payload={
                    "type": "decision.reviewed",
                    "decision_id": record.id,
                    "outcome": outcome,
                    "comment": comment.strip(),
                    "reviewer_id": reviewer.id,
                    "occurred_at": _utcnow().isoformat(),
                },
            )
            uow.commit()
            return record


def _sniff_content_type(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    return "application/octet-stream"


def _decode_image(data: bytes) -> np.ndarray:
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise PolicyViolation("stored frame is not a decodable image")
    return image


def _multiview_quality(views: Sequence[np.ndarray]) -> dict[str, Any]:
    """Minimal per-view quality gate for security-feature crops.

    The full-note preprocessor quality heuristics assume a whole banknote; they
    are not meaningful for tight security-feature views. Here we require a
    usable resolution and at least one reasonably sharp view, and keep the
    measurements in the decision record for audit.
    """
    reasons: list[str] = []
    ok = True
    min_side = min(min(int(v.shape[0]), int(v.shape[1])) for v in views)
    if min_side < 120:
        ok = False
        reasons.append(f"smallest view side {min_side}px is below the 120px minimum")
    sharpness = [
        float(cv2.Laplacian(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) for v in views
    ]
    if max(sharpness) < 20.0:
        ok = False
        reasons.append("all views look blurry (max Laplacian variance below 20)")
    return {
        "ok": ok,
        "score": round(min(1.0, min_side / 480.0), 4),
        "reasons": reasons,
        "views": len(views),
        "min_side_px": min_side,
        "sharpness": [round(s, 2) for s in sharpness],
    }


def _parse_measurement(data: bytes) -> dict[str, float] | None:
    """Parse a stored sensor-measurement payload; uncalibrated/corrupt data is ignored."""
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or not payload.get("calibration_id"):
        return None
    values = payload.get("values")
    if not isinstance(values, dict) or not values:
        return None
    parsed: dict[str, float] = {}
    for key, value in values.items():
        try:
            parsed[str(key)] = float(value)
        except (TypeError, ValueError):
            return None
    return parsed
