"""SQLAlchemy unit of work: one transaction per use case."""

from __future__ import annotations

from types import TracebackType

from sqlalchemy.orm import Session, sessionmaker

from ..db.repositories import (
    ApprovalRepository,
    AuditRepository,
    CurrencyProfileRepository,
    DecisionRepository,
    DeviceRepository,
    EvidenceObjectRepository,
    FrameRepository,
    LearningSampleRepository,
    ModelVersionRepository,
    OutboxRepository,
    RefreshTokenRepository,
    SessionRepository,
    UserRepository,
)


class SqlUnitOfWork:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._factory = session_factory
        self.session: Session = session_factory()
        self.users = UserRepository(self.session)
        self.tokens = RefreshTokenRepository(self.session)
        self.devices = DeviceRepository(self.session)
        self.sessions = SessionRepository(self.session)
        self.frames = FrameRepository(self.session)
        self.evidence_objects = EvidenceObjectRepository(self.session)
        self.learning = LearningSampleRepository(self.session)
        self.decisions = DecisionRepository(self.session)
        self.audit = AuditRepository(self.session)
        self.approvals = ApprovalRepository(self.session)
        self.profiles = CurrencyProfileRepository(self.session)
        self.models = ModelVersionRepository(self.session)
        self.outbox = OutboxRepository(self.session)

    def commit(self) -> None:
        self.session.commit()

    def rollback(self) -> None:
        self.session.rollback()

    def __enter__(self) -> SqlUnitOfWork:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        try:
            if exc_type is None:
                self.session.commit()
            else:
                self.session.rollback()
        finally:
            self.session.close()
        return None
