# BankNoteAI

Commercial development roadmap: [PLAN.md](PLAN.md), with phases, model candidates and measurable release gates. [COMMERCIAL_BACKLOG.json](COMMERCIAL_BACKLOG.json) tracks implementation separately from data/hardware validation. Phase 1 adds [dataset-governance tooling](DATASET_CONTRACT.md); its checks do not certify rights, labels or authentication performance.

## Bangladesh status

The initial market is Bangladesh (see PLAN.md). The portal UI supports an English/বাংলা toggle (header) covering navigation, headings, verdicts (বৈধ / অবৈধ · সন্দেহজনক / পর্যালোচনা আবশ্যক / ছবি আবার তুলুন) and decision details. Analyze includes a one-click sample taka fixture. **No operational BDT authentication profile is registered**: taka submissions return UNSUPPORTED (or non-PASS escalations under experimental INR reference profiles) by design until PLAN Phase 2 (authorized specimens + signed-off feature specification) and Phase 3 (qualified device) complete. Clearly-labelled **BDT scaffold profiles v0.1.0** (`BDT:100:2023`, `BDT:500:2023`, `BDT:1000:2023`, classifier-gated only, no fabricated geometry) are bundled so taka intake has a BDT identity; until a trained BDT model is approved screening always escalates to REVIEW/RESCAN. Folder auto-ingest OCR-reads each image and routes it automatically to the best enabled profile for its detected currency/denomination (exact > same currency > `BDT:100:2023` fallback). All 10 registered model bundles were verified to load and infer on the bundled taka fixtures (`tools/verify_bangladesh_models.py`, `reports/BD_MODELS_SMOKE.json`) - with synthetic-smoke weights their outputs are near-chance and prove mechanics only, not detection performance.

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

Portal: http://127.0.0.1:5080. Use `/api/v1/auth/bootstrap` in the API docs to create the first administrator with your own password (minimum 12 characters). Bootstrap is disabled once any user exists. Set `BNAI_BOOTSTRAP_TOKEN` to restrict setup and send it in `X-Bootstrap-Token`. Create a second administrator from Users & access for maker-checker operations. No default account is installed.

The default SQLite database and development keys are for local development. Keep the API bound to localhost unless deploying through a reviewed configuration. `ApiBaseUrl` or the portal environment variable `ApiBaseUrl` selects the API base URL. Tokens are held in a server circuit, refreshed while in use, and disappear on a full page reload.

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

## User administration and testing access

Administrators use **Users & access** to search/filter/page the directory, create accounts, change roles/contact details, activate/deactivate accounts, reset passwords and revoke sessions. **Roles & permissions** shows the server's five-role matrix. New accounts require a password change by default. **My account** lets every user change their own password. Role/status/password changes revoke existing access and refresh tokens; administrators cannot demote/deactivate themselves. Account removal uses deactivation so history remains intact.

Overview, decisions and evidence, profiles, devices, models, audit records, approvals and user administration now use tables.

During local testing, run `python tools/setup_testing_users.py` then `powershell -NoProfile -File tools/start-local.ps1 -RestartPortal`. The login page shows dedicated `test.admin`, `test.supervisor`, `test.auditor`, `test.operator` and `test.service` accounts with one-click sign-in and a Show passwords option. These are separate from your normal administrator account. Credentials live only in ignored `.local/portal-development.json`. The portal must run in Development; Production ignores the testing configuration even if its flag is enabled.

End testing with `python tools/setup_testing_users.py --disable`. This hides quick login, deactivates the five test accounts and revokes their sessions. Restart the portal if a previously opened page still shows the panel. Running the setup again reactivates the same accounts without changing normal users.

Portal rendering/security checks: `dotnet run --project portal.tests/BankNoteAI.Portal.Tests.csproj --configuration Release`. Add `-- --live-config <absolute-path-to-.local/portal-development.json>` to also render the real PostgreSQL-backed administrator directory. Static checks use fixture credentials and make no API calls.
