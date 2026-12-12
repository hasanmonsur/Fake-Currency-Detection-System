"""Email alert service: per-device / per-branch decision-result subscriptions.

Rules live in the database (alert_rules) and are managed from the portal
Sync page. After a decision is persisted, enabled rules matching the
decision's device, branch (device location) and result trigger an email to
the rule's recipients via SMTP when configured; otherwise the intended
dispatch is audit-logged as skipped so operators can see the gap instead of
failures hiding. Alert failures never fail the decision itself.
"""

from __future__ import annotations

import logging
import smtplib
from collections.abc import Callable
from email.message import EmailMessage
from typing import Any

from ..domain.errors import PolicyViolation
from ..infrastructure.db.models import AlertRuleRecord
from .ports import UnitOfWork

logger = logging.getLogger(__name__)

UowFactory = Callable[[], UnitOfWork]
EmailSender = Callable[[list[str], str, str], None]

RESULTS = ("PASS", "REVIEW", "SUSPECT", "RESCAN", "UNSUPPORTED", "DEVICE_ERROR")


def smtp_sender(settings: Any) -> EmailSender:
    """Build the production sender from SMTP settings (never called when unconfigured)."""

    def send(recipients: list[str], subject: str, body: str) -> None:
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = settings.smtp_from
        message["To"] = ", ".join(recipients)
        message.set_content(body)
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as server:
            if settings.smtp_use_tls:
                server.starttls()
            if settings.smtp_username:
                server.login(settings.smtp_username, settings.smtp_password or "")
            server.send_message(message)

    return send


class AlertService:
    def __init__(
        self,
        uow_factory: UowFactory,
        settings: Any,
        sender: EmailSender | None = None,
    ) -> None:
        self.uow_factory = uow_factory
        self.settings = settings
        self._sender = sender

    @property
    def smtp_configured(self) -> bool:
        return bool(getattr(self.settings, "smtp_configured", False))

    # ------------------------------------------------------------------
    # Rule management (portal Sync page / API)
    # ------------------------------------------------------------------
    def create_rule(
        self,
        *,
        actor: Any,
        name: str,
        device_id: str | None,
        branch: str | None,
        results: list[str],
        emails: list[str],
    ) -> AlertRuleRecord:
        if not name.strip():
            raise PolicyViolation("rule name is required")
        results = [r.strip().upper() for r in results if r.strip()]
        bad = [r for r in results if r not in RESULTS]
        if bad:
            raise PolicyViolation(f"unknown result codes: {bad}")
        cleaned_emails = [e.strip() for e in emails if e.strip()]
        if not cleaned_emails or any("@" not in e for e in cleaned_emails):
            raise PolicyViolation("at least one valid recipient email is required")
        with self.uow_factory() as uow:
            if device_id is not None and uow.devices.get(device_id) is None:
                raise PolicyViolation(f"unknown device {device_id}")
            rule = uow.alert_rules.add(
                AlertRuleRecord(
                    name=name.strip(),
                    device_id=device_id,
                    branch=(branch.strip() if branch and branch.strip() else None),
                    results=results,
                    emails=cleaned_emails,
                    enabled=True,
                    created_by=actor.id,
                )
            )
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="alert.rule_created",
                resource_type="alert_rule",
                resource_id=rule.id,
                payload={
                    "name": rule.name,
                    "device_id": device_id,
                    "branch": branch,
                    "results": results,
                    "recipients": len(cleaned_emails),
                },
            )
            uow.commit()
            return rule

    def list_rules(self) -> list[AlertRuleRecord]:
        with self.uow_factory() as uow:
            rules = list(uow.alert_rules.list())
            uow.commit()
            return rules

    def set_rule_enabled(self, *, rule_id: str, enabled: bool, actor: Any) -> AlertRuleRecord:
        with self.uow_factory() as uow:
            rule = uow.alert_rules.get(rule_id)
            if rule is None:
                raise PolicyViolation(f"unknown alert rule {rule_id}")
            rule.enabled = enabled
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="alert.rule_toggled",
                resource_type="alert_rule",
                resource_id=rule.id,
                payload={"enabled": enabled},
            )
            uow.commit()
            return rule

    def delete_rule(self, *, rule_id: str, actor: Any) -> None:
        with self.uow_factory() as uow:
            rule = uow.alert_rules.get(rule_id)
            if rule is None:
                raise PolicyViolation(f"unknown alert rule {rule_id}")
            name = rule.name
            uow.alert_rules.delete(rule_id)
            uow.audit.append(
                actor=actor.username,
                actor_role=actor.role,
                action="alert.rule_deleted",
                resource_type="alert_rule",
                resource_id=rule_id,
                payload={"name": name},
            )
            uow.commit()

    # ------------------------------------------------------------------
    # Dispatch after a decision is persisted
    # ------------------------------------------------------------------
    def evaluate(
        self, *, decision_id: str, result: str, device_id: str | None, profile_key: str
    ) -> None:
        """Send/audit alerts for every enabled rule matching this decision."""
        with self.uow_factory() as uow:
            rules = list(uow.alert_rules.list(enabled_only=True))
            branch: str | None = None
            if device_id:
                device = uow.devices.get(device_id)
                if device is not None:
                    branch = device.location
            uow.commit()

        for rule in rules:
            if rule.device_id is not None and rule.device_id != device_id:
                continue
            if rule.branch and (
                branch is None or rule.branch.strip().casefold() != branch.strip().casefold()
            ):
                continue
            if rule.results and result not in rule.results:
                continue
            self._dispatch(
                rule=rule,
                decision_id=decision_id,
                result=result,
                device_id=device_id,
                branch=branch,
                profile_key=profile_key,
            )

    def _dispatch(
        self, *, rule, decision_id: str, result: str, device_id, branch, profile_key: str
    ) -> None:
        recipients = list(rule.emails or [])
        subject = f"BankNoteAI alert [{result}] {profile_key} decision {decision_id[:8]}"
        body = (
            f"A banknote decision requires attention.\n\n"
            f"Decision: {decision_id}\nResult: {result}\nProfile: {profile_key}\n"
            f"Device: {device_id or 'manual upload'}\nBranch: {branch or '—'}\n"
            f"Rule: {rule.name}\n\nOpen the portal Decisions page for the full evidence trail.\n"
        )
        action = "alert.sent"
        payload: dict[str, Any] = {
            "rule_id": rule.id,
            "rule_name": rule.name,
            "decision_id": decision_id,
            "result": result,
            "device_id": device_id,
            "branch": branch,
            "recipients": recipients,
        }
        if not self.smtp_configured and self._sender is None:
            action = "alert.skipped"
            payload["reason"] = "smtp_not_configured"
            logger.warning(
                "alert rule %s matched decision %s but SMTP is not configured",
                rule.name,
                decision_id,
            )
        else:
            try:
                sender = self._sender or smtp_sender(self.settings)
                sender(recipients, subject, body)
            except Exception as exc:  # noqa: BLE001 - alerting must never fail a decision
                action = "alert.failed"
                payload["error"] = f"{type(exc).__name__}: {exc}"
                logger.exception("alert rule %s dispatch failed", rule.name)
        with self.uow_factory() as uow:
            uow.audit.append(
                actor="alert-service",
                actor_role="SYSTEM",
                action=action,
                resource_type="decision",
                resource_id=decision_id,
                payload=payload,
            )
            uow.commit()
