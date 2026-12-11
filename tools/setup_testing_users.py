"""Enable/disable dedicated local-development quick logins, without changing real users."""

from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path

from sqlalchemy import select

from banknoteai.application.users import UserManagementService
from banknoteai.config import Settings
from banknoteai.infrastructure.db.models import User
from banknoteai.infrastructure.db.session import create_engine_from_settings, create_session_factory
from banknoteai.infrastructure.db.uow import SqlUnitOfWork

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".local" / "portal-development.json"
ROLES = {
    "ADMIN": "Administrator",
    "SUPERVISOR": "Supervisor",
    "AUDITOR": "Auditor",
    "OPERATOR": "Operator",
    "SERVICE": "Service account",
}


def provision(settings: Settings, config_path: Path, *, disable=False):
    if settings.env != "dev":
        raise ValueError("testing logins can only be provisioned in the dev environment")
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {"TestingLogin": {"Enabled": False, "Accounts": {}}}
    )
    options = config["TestingLogin"]
    accounts = options["Accounts"]
    engine = create_engine_from_settings(settings)
    try:
        factory = create_session_factory(engine)
        with factory() as session:
            test_ids = {a["Id"] for a in accounts.values()}
            actor = session.scalars(
                select(User)
                .where(User.active.is_(True), User.role == "ADMIN")
                .order_by(User.created_at)
            ).all()
            actor = next(
                (u for u in actor if u.id not in test_ids and not u.username.startswith("test.")),
                None,
            )
            if actor is None:
                raise ValueError(
                    "a non-test administrator must exist before provisioning test users"
                )
        service = UserManagementService(lambda: SqlUnitOfWork(factory))
        if disable:
            options["Enabled"] = False
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            for account in accounts.values():
                user = service.get(actor, account["Id"])
                if user["username"] != account["Username"] or not user["username"].startswith(
                    "test."
                ):
                    raise ValueError("testing account identity mismatch; no account was changed")
            for account in accounts.values():
                service.update(actor, account["Id"], {"active": False})
            return {"enabled": False, "accounts": len(accounts)}
        for role, label in ROLES.items():
            existing = accounts.get(role)
            if existing:
                user = service.get(actor, existing["Id"])
                if user["username"] != existing["Username"] or user["role"] != role:
                    raise ValueError(
                        "testing account identity/role mismatch; credentials were not changed"
                    )
                if not user["active"]:
                    service.update(actor, existing["Id"], {"active": True})
                continue
            username = "test." + role.lower()
            password = secrets.token_urlsafe(18)
            user = service.create(
                actor,
                username=username,
                email=f"{username}@banknoteai.local",
                password=password,
                role=role,
                must_change_password=False,
            )
            accounts[role] = {
                "Id": user["id"],
                "Label": label,
                "Username": username,
                "Password": password,
            }
            # Persist after each creation so interrupted provisioning is resumable.
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        options["Enabled"] = True
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return {"enabled": True, "accounts": len(accounts)}
    finally:
        engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disable", action="store_true")
    args = parser.parse_args()
    settings = Settings(_env_file=ROOT / "backend" / ".env")
    result = provision(settings, CONFIG, disable=args.disable)
    print(
        f"Testing quick logins: {'enabled' if result['enabled'] else 'disabled'} ({result['accounts']} accounts)"
    )
    print("Local credentials: .local/portal-development.json (Git ignored)")


if __name__ == "__main__":
    main()
