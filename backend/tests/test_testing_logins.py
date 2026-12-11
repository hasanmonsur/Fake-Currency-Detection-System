import json
import runpy
from pathlib import Path

import pytest
from test_api import bootstrap, login

from banknoteai.config import Settings
from banknoteai.infrastructure.db.models import User

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "setup_testing_users.py"


def test_testing_accounts_are_dev_only_reversible_and_do_not_replace_admin(client, tmp_path):
    bootstrap(client)
    admin_pair = login(client)
    client.headers["Authorization"] = "Bearer " + admin_pair["access_token"]
    provision = runpy.run_path(str(SCRIPT))["provision"]
    settings = Settings(
        _env_file=None, env="dev", database_url=client.app.state.settings.database_url
    )
    config = tmp_path / "local" / "testing.json"
    assert provision(settings, config) == {"enabled": True, "accounts": 5}
    data = json.loads(config.read_text())
    accounts = data["TestingLogin"]["Accounts"]
    assert set(accounts) == {"ADMIN", "SUPERVISOR", "AUDITOR", "OPERATOR", "SERVICE"}
    for role, account in accounts.items():
        pair = client.post(
            "/api/v1/auth/login",
            json={"username": account["Username"], "password": account["Password"]},
        )
        assert pair.status_code == 200, pair.text
        assert pair.json()["user"]["role"] == role
        assert pair.json()["user"]["must_change_password"] is False
    assert provision(settings, config) == {"enabled": True, "accounts": 5}
    assert json.loads(config.read_text())["TestingLogin"]["Accounts"] == accounts
    assert provision(settings, config, disable=True) == {"enabled": False, "accounts": 5}
    assert json.loads(config.read_text())["TestingLogin"]["Enabled"] is False
    with client.app.state.session_factory() as session:
        assert session.query(User).filter_by(active=True).count() == 1
        assert session.query(User).filter_by(username="admin", active=True, role="ADMIN").one()
    for account in accounts.values():
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"username": account["Username"], "password": account["Password"]},
            ).status_code
            == 401
        )
    assert login(client)["user"]["role"] == "ADMIN"
    assert provision(settings, config) == {"enabled": True, "accounts": 5}


def test_testing_provisioner_rejects_non_development_environment(client, tmp_path):
    bootstrap(client)
    provision = runpy.run_path(str(SCRIPT))["provision"]
    settings = Settings(
        _env_file=None, env="staging", database_url=client.app.state.settings.database_url
    )
    config = tmp_path / "must-not-exist.json"
    with pytest.raises(ValueError, match="dev environment"):
        provision(settings, config)
    assert not config.exists()
