"""SQLAlchemy repository implementations.

Repositories own all query logic. They receive an open ``Session`` from the unit of
work and never commit on their own, so a use case can persist a decision, its
audit event and its outbox message atomically.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from ...domain.audit import GENESIS_HASH, compute_event_hash
from .models import (
    AlertRuleRecord,
    ApprovalRequest,
    AuditChainState,
    AuditEvent,
    CaptureFrame,
    CaptureSession,
    CurrencyProfileRecord,
    DecisionRecord,
    Device,
    EvidenceObject,
    JobSettingRecord,
    LearningSample,
    ModelVersion,
    OutboxMessage,
    PasswordResetRecord,
    RefreshToken,
    User,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class UserRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, user_id: str) -> User | None:
        return self.session.get(User, user_id)

    def by_username(self, username: str) -> User | None:
        return self.session.scalar(select(User).where(User.username == username))

    def by_email(self, email: str) -> User | None:
        return self.session.scalar(
            select(User).where(func.lower(User.email) == email.strip().casefold())
        )

    def list(self) -> Sequence[User]:
        return self.session.scalars(select(User).order_by(User.username)).all()

    def add(self, user: User) -> User:
        self.session.add(user)
        self.session.flush()
        return user

    def touch_login(self, user: User) -> None:
        user.last_login_at = _utcnow()


class RefreshTokenRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, token: RefreshToken) -> RefreshToken:
        self.session.add(token)
        self.session.flush()
        return token

    def by_hash(self, token_hash: str) -> RefreshToken | None:
        return self.session.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == token_hash)
        )

    def revoke(self, token: RefreshToken) -> None:
        token.revoked_at = _utcnow()
        self.session.flush()

    def revoke_all_for_user(self, user_id: str) -> int:
        result = self.session.execute(
            update(RefreshToken)
            .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
            .values(revoked_at=_utcnow())
        )
        return int(result.rowcount or 0)


class DeviceRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, device_id: str) -> Device | None:
        return self.session.get(Device, device_id)

    def by_serial(self, serial: str) -> Device | None:
        return self.session.scalar(select(Device).where(Device.serial_number == serial))

    def list(self) -> Sequence[Device]:
        return self.session.scalars(select(Device).order_by(Device.name)).all()

    def add(self, device: Device) -> Device:
        self.session.add(device)
        self.session.flush()
        return device

    def touch(self, device: Device, status: str | None = None) -> None:
        device.last_seen_at = _utcnow()
        if status:
            device.status = status


class SessionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, session_id: str) -> CaptureSession | None:
        return self.session.scalar(
            select(CaptureSession).where(CaptureSession.id == session_id).with_for_update()
        )

    def add(self, capture: CaptureSession) -> CaptureSession:
        self.session.add(capture)
        self.session.flush()
        return capture

    def commit(self, capture: CaptureSession, status: str = "COMPLETED") -> None:
        capture.status = status
        capture.completed_at = _utcnow()
        self.session.flush()


class FrameRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def for_session(self, session_id: str) -> Sequence[CaptureFrame]:
        return self.session.scalars(
            select(CaptureFrame)
            .where(CaptureFrame.session_id == session_id)
            .order_by(CaptureFrame.captured_at)
        ).all()

    def add(self, frame: CaptureFrame) -> CaptureFrame:
        self.session.add(frame)
        self.session.flush()
        return frame

    def replace(self, frame: CaptureFrame) -> CaptureFrame:
        self.session.add(frame)
        self.session.flush()
        return frame

    def shas(self) -> list[str]:
        """Distinct evidence digests still referenced by capture frames."""
        return list(self.session.scalars(select(CaptureFrame.sha256).distinct()).all())


class EvidenceObjectRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_sha(self, sha256: str) -> EvidenceObject | None:
        return self.session.scalar(select(EvidenceObject).where(EvidenceObject.sha256 == sha256))

    def add(self, obj: EvidenceObject) -> EvidenceObject:
        self.session.add(obj)
        self.session.flush()
        return obj

    def list_all(self) -> Sequence[EvidenceObject]:
        return self.session.scalars(select(EvidenceObject)).all()

    def delete_by_shas(self, shas: Sequence[str]) -> int:
        values = list(shas)
        if not values:
            return 0
        result = self.session.execute(
            delete(EvidenceObject).where(EvidenceObject.sha256.in_(values))
        )
        self.session.flush()
        return int(result.rowcount or 0)


class DecisionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, record: DecisionRecord) -> DecisionRecord:
        self.session.add(record)
        self.session.flush()
        return record

    def get(self, decision_id: str) -> DecisionRecord | None:
        return self.session.get(DecisionRecord, decision_id)

    def list(
        self,
        *,
        result: str | None = None,
        profile_key: str | None = None,
        operator_id: str | None = None,
        device_id: str | None = None,
        since: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[DecisionRecord]:
        query = select(DecisionRecord).order_by(DecisionRecord.created_at.desc())
        if result:
            query = query.where(DecisionRecord.result == result)
        if profile_key:
            query = query.where(DecisionRecord.profile_key == profile_key)
        if operator_id:
            query = query.where(DecisionRecord.operator_id == operator_id)
        if device_id:
            query = query.where(DecisionRecord.device_id == device_id)
        if since:
            query = query.where(DecisionRecord.created_at >= since)
        return self.session.scalars(query.limit(limit).offset(offset)).all()

    def by_image_sha(self, sha256: str, profile_key: str) -> DecisionRecord | None:
        return self.session.scalar(
            select(DecisionRecord)
            .where(
                DecisionRecord.image_sha256 == sha256,
                DecisionRecord.profile_key == profile_key,
            )
            .order_by(DecisionRecord.created_at.desc())
        )

    def any_by_image_sha(self, sha256: str) -> DecisionRecord | None:
        return self.session.scalar(
            select(DecisionRecord)
            .where(DecisionRecord.image_sha256 == sha256)
            .order_by(DecisionRecord.created_at.desc())
        )

    def delete_all(self) -> int:
        result = self.session.execute(delete(DecisionRecord))
        self.session.flush()
        return int(result.rowcount or 0)

    def counts_by_result(self, since: datetime | None = None) -> dict[str, int]:
        query = select(DecisionRecord.result, func.count(DecisionRecord.id)).group_by(
            DecisionRecord.result
        )
        if since:
            query = query.where(DecisionRecord.created_at >= since)
        return {result: count for result, count in self.session.execute(query).all()}

    def unsynced(self, limit: int = 100) -> Sequence[DecisionRecord]:
        return self.session.scalars(
            select(DecisionRecord)
            .where(DecisionRecord.synced_at.is_(None))
            .order_by(DecisionRecord.created_at)
            .limit(limit)
        ).all()

    def mark_synced(self, record: DecisionRecord, when: datetime | None = None) -> None:
        record.synced_at = when or _utcnow()
        self.session.flush()

    def review(
        self,
        record: DecisionRecord,
        *,
        reviewer_id: str,
        outcome: str,
        comment: str,
    ) -> None:
        record.reviewed_by = reviewer_id
        record.review_outcome = outcome
        record.review_comment = comment
        record.reviewed_at = _utcnow()
        self.session.flush()


class AuditRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def append(
        self,
        *,
        actor: str,
        actor_role: str,
        action: str,
        resource_type: str,
        resource_id: str | None,
        payload: dict[str, Any] | None = None,
    ) -> AuditEvent:
        state = self.session.get(AuditChainState, 1, with_for_update=True)
        if state is None:
            state = AuditChainState(id=1, head_hash=GENESIS_HASH, head_seq=0)
            self.session.add(state)
            self.session.flush()

        body = payload or {}
        event = AuditEvent(
            actor=actor,
            actor_role=actor_role,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            payload=body,
            prev_hash=state.head_hash,
            event_hash=compute_event_hash(state.head_hash, body),
            occurred_at=_utcnow(),
        )
        self.session.add(event)
        self.session.flush()
        state.head_hash = event.event_hash
        state.head_seq = event.seq
        self.session.flush()
        return event

    def list(
        self, *, limit: int = 100, offset: int = 0, action: str | None = None
    ) -> Sequence[AuditEvent]:
        query = select(AuditEvent).order_by(AuditEvent.seq)
        if action:
            query = query.where(AuditEvent.action == action)
        return self.session.scalars(query.offset(offset).limit(limit)).all()

    def all_for_verification(self) -> Sequence[AuditEvent]:
        return self.session.scalars(select(AuditEvent).order_by(AuditEvent.seq)).all()

    def count_recent(self, *, action: str, actor: str, since: datetime) -> int:
        return int(
            self.session.scalar(
                select(func.count(AuditEvent.seq)).where(
                    AuditEvent.action == action,
                    AuditEvent.actor == actor,
                    AuditEvent.occurred_at >= since,
                )
            )
            or 0
        )


class ApprovalRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, approval: ApprovalRequest) -> ApprovalRequest:
        self.session.add(approval)
        self.session.flush()
        return approval

    def get(self, approval_id: str) -> ApprovalRequest | None:
        return self.session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.id == approval_id).with_for_update()
        )

    def list(self, status: str | None = None, limit: int = 100) -> Sequence[ApprovalRequest]:
        query = select(ApprovalRequest).order_by(ApprovalRequest.created_at.desc())
        if status:
            query = query.where(ApprovalRequest.status == status)
        return self.session.scalars(query.limit(limit)).all()

    def pending_for(self, make_checker_kind: str) -> Sequence[ApprovalRequest]:
        return self.session.scalars(
            select(ApprovalRequest)
            .where(
                ApprovalRequest.kind == make_checker_kind,
                ApprovalRequest.status == "PENDING",
            )
            .order_by(ApprovalRequest.created_at)
        ).all()

    def decide(
        self,
        approval: ApprovalRequest,
        *,
        checker_id: str,
        status: str,
        comment: str | None,
    ) -> None:
        approval.status = status
        approval.checker_id = checker_id
        approval.comment = comment
        approval.decided_at = _utcnow()
        self.session.flush()

    def delete(self, approval: ApprovalRequest) -> None:
        self.session.delete(approval)
        self.session.flush()


class CurrencyProfileRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_key(self, key: str) -> CurrencyProfileRecord | None:
        return self.session.scalar(
            select(CurrencyProfileRecord).where(CurrencyProfileRecord.key == key)
        )

    def all(self) -> Sequence[CurrencyProfileRecord]:
        return self.session.scalars(
            select(CurrencyProfileRecord).order_by(CurrencyProfileRecord.key)
        ).all()

    def upsert(self, record: CurrencyProfileRecord) -> CurrencyProfileRecord:
        self.session.add(record)
        self.session.flush()
        return record

    def delete_by_key(self, key: str) -> bool:
        record = self.by_key(key)
        if record is None:
            return False
        self.session.delete(record)
        self.session.flush()
        return True


class ModelVersionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, model: ModelVersion) -> ModelVersion:
        self.session.add(model)
        self.session.flush()
        return model

    def get(self, model_id: str) -> ModelVersion | None:
        return self.session.get(ModelVersion, model_id)

    def by_name_version(self, name: str, version: str) -> ModelVersion | None:
        return self.session.scalar(
            select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version)
        )

    def list(self, name: str | None = None) -> Sequence[ModelVersion]:
        query = select(ModelVersion).order_by(ModelVersion.created_at.desc())
        if name:
            query = query.where(ModelVersion.name == name)
        return self.session.scalars(query).all()

    def active(self, kind: str) -> ModelVersion | None:
        return self.session.scalar(
            select(ModelVersion)
            .where(ModelVersion.kind == kind, ModelVersion.status == "ACTIVE")
            .order_by(ModelVersion.activated_at.desc())
        )

    def activate(self, model: ModelVersion, *, actor_id: str) -> None:
        # Demote any other active model of the same name.
        for other in self.session.scalars(
            select(ModelVersion).where(
                ModelVersion.kind == model.kind,
                ModelVersion.status == "ACTIVE",
                ModelVersion.id != model.id,
            )
        ).all():
            other.status = "SUPERSEDED"
        model.status = "ACTIVE"
        model.activated_at = _utcnow()
        model.activated_by = actor_id
        self.session.flush()

    def suspend(self, model: ModelVersion) -> None:
        model.status = "SUSPENDED"
        self.session.flush()

    def delete(self, model: ModelVersion) -> None:
        self.session.delete(model)
        self.session.flush()

    def previous_active(self, kind: str) -> ModelVersion | None:
        return self.session.scalar(
            select(ModelVersion)
            .where(ModelVersion.kind == kind, ModelVersion.status == "SUPERSEDED")
            .order_by(ModelVersion.activated_at.desc())
        )


class OutboxRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(
        self,
        *,
        aggregate_type: str,
        aggregate_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
    ) -> OutboxMessage:
        existing = self.session.scalar(
            select(OutboxMessage).where(OutboxMessage.idempotency_key == idempotency_key)
        )
        if existing is not None:
            return existing
        message = OutboxMessage(
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            idempotency_key=idempotency_key,
            payload=payload,
        )
        self.session.add(message)
        self.session.flush()
        return message

    def claim(self, limit: int, now: datetime | None = None) -> Sequence[OutboxMessage]:
        now = now or _utcnow()
        return self.session.scalars(
            select(OutboxMessage)
            .where(
                OutboxMessage.status.in_(("PENDING", "FAILED")),
                (OutboxMessage.next_attempt_at.is_(None)) | (OutboxMessage.next_attempt_at <= now),
            )
            .order_by(OutboxMessage.created_at)
            .limit(limit)
            .with_for_update(skip_locked=True)
        ).all()

    def mark_published(self, message: OutboxMessage, when: datetime | None = None) -> None:
        message.status = "PUBLISHED"
        message.published_at = when or _utcnow()
        message.last_error = None
        self.session.flush()

    def mark_failed(self, message: OutboxMessage, error: str, *, max_attempts: int) -> None:
        message.attempts += 1
        message.last_error = error[:2000]
        if message.attempts >= max_attempts:
            message.status = "DEAD"
        else:
            message.status = "FAILED"
            backoff = min(3600, 2**message.attempts)
            message.next_attempt_at = _utcnow() + timedelta(seconds=backoff)
        self.session.flush()

    def pending_count(self) -> int:
        return int(
            self.session.scalar(
                select(func.count(OutboxMessage.id)).where(
                    OutboxMessage.status.in_(("PENDING", "FAILED"))
                )
            )
            or 0
        )

    def delete_by_aggregate(self, aggregate_type: str) -> int:
        result = self.session.execute(
            delete(OutboxMessage).where(OutboxMessage.aggregate_type == aggregate_type)
        )
        self.session.flush()
        return int(result.rowcount or 0)

    def get(self, message_id: str) -> OutboxMessage | None:
        return self.session.get(OutboxMessage, message_id)

    def dead_letter(self, limit: int = 50) -> Sequence[OutboxMessage]:
        return self.session.scalars(
            select(OutboxMessage)
            .where(OutboxMessage.status == "DEAD")
            .order_by(OutboxMessage.created_at)
            .limit(limit)
        ).all()

    def requeue(self, message: OutboxMessage) -> None:
        """Return a dead message to the retry queue with a fresh attempt budget."""
        message.status = "PENDING"
        message.attempts = 0
        message.next_attempt_at = None
        message.last_error = None
        self.session.flush()


class LearningSampleRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, sample: LearningSample) -> LearningSample:
        self.session.add(sample)
        self.session.flush()
        return sample

    def get(self, sample_id: str) -> LearningSample | None:
        return self.session.get(LearningSample, sample_id)

    def by_sha(self, sha256: str) -> LearningSample | None:
        return self.session.scalar(select(LearningSample).where(LearningSample.sha256 == sha256))

    def list(self, *, profile_key: str | None = None, limit: int = 100) -> Sequence[LearningSample]:
        query = select(LearningSample).order_by(LearningSample.created_at.desc())
        if profile_key:
            query = query.where(LearningSample.profile_key == profile_key)
        return self.session.scalars(query.limit(limit)).all()

    def delete(self, sample: LearningSample) -> None:
        self.session.delete(sample)
        self.session.flush()

    def delete_all(self) -> int:
        result = self.session.execute(delete(LearningSample))
        self.session.flush()
        return int(result.rowcount or 0)


class JobSettingRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def by_name(self, name: str) -> JobSettingRecord | None:
        return self.session.scalar(select(JobSettingRecord).where(JobSettingRecord.name == name))

    def all(self) -> Sequence[JobSettingRecord]:
        return self.session.scalars(select(JobSettingRecord).order_by(JobSettingRecord.name)).all()

    def set_enabled(self, name: str, enabled: bool) -> JobSettingRecord:
        record = self.by_name(name)
        if record is None:
            record = JobSettingRecord(name=name, enabled=enabled)
            self.session.add(record)
        else:
            record.enabled = enabled
        self.session.flush()
        return record

    def set_interval(self, name: str, interval_seconds: int | None) -> JobSettingRecord:
        record = self.by_name(name)
        if record is None:
            record = JobSettingRecord(name=name, interval_seconds=interval_seconds)
            self.session.add(record)
        else:
            record.interval_seconds = interval_seconds
        self.session.flush()
        return record

    def set_deleted(self, name: str, deleted: bool) -> JobSettingRecord:
        record = self.by_name(name)
        if record is None:
            record = JobSettingRecord(name=name, deleted=deleted)
            self.session.add(record)
        else:
            record.deleted = deleted
        self.session.flush()
        return record

    def deleted_names(self) -> list[str]:
        return list(
            self.session.scalars(
                select(JobSettingRecord.name).where(JobSettingRecord.deleted.is_(True))
            ).all()
        )


class AlertRuleRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, rule: AlertRuleRecord) -> AlertRuleRecord:
        self.session.add(rule)
        self.session.flush()
        return rule

    def get(self, rule_id: str) -> AlertRuleRecord | None:
        return self.session.get(AlertRuleRecord, rule_id)

    def list(self, *, enabled_only: bool = False) -> Sequence[AlertRuleRecord]:
        query = select(AlertRuleRecord).order_by(AlertRuleRecord.created_at)
        if enabled_only:
            query = query.where(AlertRuleRecord.enabled.is_(True))
        return self.session.scalars(query).all()

    def delete(self, rule_id: str) -> bool:
        record = self.get(rule_id)
        if record is None:
            return False
        self.session.delete(record)
        self.session.flush()
        return True


class PasswordResetRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, record: PasswordResetRecord) -> PasswordResetRecord:
        self.session.add(record)
        self.session.flush()
        return record

    def by_hash(self, token_hash: str) -> PasswordResetRecord | None:
        return self.session.scalar(
            select(PasswordResetRecord).where(PasswordResetRecord.token_hash == token_hash)
        )

    def invalidate_open(self, user_id: str, *, now: datetime) -> int:
        result = self.session.execute(
            update(PasswordResetRecord)
            .where(
                PasswordResetRecord.user_id == user_id,
                PasswordResetRecord.used_at.is_(None),
            )
            .values(used_at=now)
        )
        self.session.flush()
        return int(result.rowcount or 0)

    def consume(self, record: PasswordResetRecord, *, now: datetime) -> None:
        record.used_at = now
        self.session.flush()


__all__ = [
    "ApprovalRepository",
    "AuditRepository",
    "CurrencyProfileRepository",
    "DecisionRepository",
    "DeviceRepository",
    "EvidenceObjectRepository",
    "FrameRepository",
    "LearningSampleRepository",
    "ModelVersionRepository",
    "OutboxRepository",
    "RefreshTokenRepository",
    "SessionRepository",
    "UserRepository",
]
