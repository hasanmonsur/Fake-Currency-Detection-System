"""Domain-level exceptions. They carry no HTTP knowledge."""

from __future__ import annotations


class DomainError(Exception):
    """Base class for all expected business failures."""


class UnsupportedCurrencyError(DomainError):
    pass


class UnsupportedSeriesError(DomainError):
    pass


class InvalidEvidenceError(DomainError):
    pass


class PolicyViolation(DomainError):
    pass


class AuthenticationFailedError(DomainError):
    pass


class NotAuthorizedError(DomainError):
    pass


class MakerCheckerError(DomainError):
    """Raised when a maker attempts to approve their own change, or a checker is invalid."""


class DeviceError(DomainError):
    pass


class ModelRejectedError(DomainError):
    pass
