# BankNoteAI

A local development platform for evidence-based banknote screening: FastAPI, OpenCV, SQLAlchemy, encrypted evidence, a deterministic decision engine and an ASP.NET Core Blazor management portal.

**Status:** usable software foundation; not approved for banking production. Sensor drivers, authorized specimen provenance, independently validated classification/anomaly models and institutional security qualification remain release gates. The included RGB reference profiles are experimental. They do not establish full banknote authenticity or current legal-tender status.

## Run locally

Requires Python 3.12+ and .NET 10 SDK.

```powershell
cd backend
python -m pip install -e ".[dev]"
banknoteai
```

API: http://127.0.0.1:8000/docs. In another terminal:

```powershell
cd portal
dotnet run --no-launch-profile --urls http://127.0.0.1:5080
```

Portal: http://127.0.0.1:5080. Use `/api/v1/auth/bootstrap` in the API docs to create the first administrator with your own password (minimum 10 characters). Bootstrap is disabled once any user exists. Set `BNAI_BOOTSTRAP_TOKEN` to restrict setup and send it in `X-Bootstrap-Token`. Create a second administrator with `/api/v1/users/` for maker-checker operations. No default account is installed.

The default SQLite database and development keys are for local development. Keep the API bound to localhost unless deploying through a reviewed configuration. `ApiBaseUrl` or the portal environment variable `ApiBaseUrl` selects the API base URL. Tokens are held in a server circuit and disappear on a full page reload.

## Validate

```powershell
cd backend
python -m pytest
python -m ruff check src tests
python -m ruff format --check src tests migrations
cd ../portal
dotnet build
```

See [PLAN.md](PLAN.md), [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md), [USER_MANUAL.md](USER_MANUAL.md) and [MODEL_VALIDATION_REPORT.md](MODEL_VALIDATION_REPORT.md). Full OpenAPI specification: `backend/openapi.json`.

User-supplied taka image regression cases: `python -m pytest tests/test_taka_images.py` from `backend`. All eight images are bundled as test fixtures with checksums; an approved BDT authentication profile is not included.

## Local PostgreSQL and login

The current local setup uses the existing PostgreSQL service on `localhost:5432`, database `banknoteai`. Its connection URL is in the ignored `backend/.env`. Portal credentials are in the ignored `.local/login.json`; the account password is stored as an Argon2 hash in PostgreSQL. The previous SQLite file is preserved.

Start the API and published portal with `powershell -NoProfile -File tools/start-local.ps1`. After changing database configuration, add `-RestartApi` to reload it. The existing PostgreSQL Windows service must be running.

For a fresh installation, install the backend, set `BNAI_POSTGRES_PASSWORD` in your process environment, and run `python tools/setup_postgres.py --host localhost --port 5432 --user postgres`. The command creates a missing database, applies Alembic migrations, seeds profiles and creates the first admin with a generated password. It does not reset existing account passwords. Use a dedicated database role for a deployed environment.

To include the PostgreSQL integration test, set `BNAI_TEST_POSTGRES_URL` to a test connection URL and run `python -m pytest` from `backend`. That test uses a uniquely named temporary schema and removes only its own schema afterward; the regular tests remain isolated SQLite tests. The PostgreSQL role must be permitted to create/drop schemas.
