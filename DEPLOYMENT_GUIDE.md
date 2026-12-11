# Deployment and operations

Follow README for local installation. API entry point: `banknoteai`; portal: `dotnet run --no-launch-profile --urls http://127.0.0.1:5080`. Set portal `ApiBaseUrl` to the API URL. Local SQLite schema/profile seeding occurs only in dev/test.

For a fresh managed database, set `BNAI_DATABASE_URL` (PostgreSQL uses `postgresql+psycopg://...`) and run `python -m alembic upgrade head` from `backend`. Explicitly seed reviewed profiles with `python -m banknoteai.infrastructure.seed`; this never replaces existing profiles. Never enable experimental reference profiles in production without approval and validation.

Windows local provisioning is available with `tools/setup_postgres.py`. It reads the provisioning password from `BNAI_POSTGRES_PASSWORD`, connects to an existing server, creates `banknoteai` if absent, applies migrations and creates the first administrator. Configuration is stored in ignored `backend/.env`, and generated portal credentials in ignored `.local/login.json`, with local filesystem access restricted to the current user. `tools/start-local.ps1 -RestartApi` restarts the local API to load that configuration while keeping the portal available. It does not stop or reconfigure the PostgreSQL Windows service. The supplied local database login is a development configuration; deployed installations need their own least-privilege role and secret management.

Production configuration requires `BNAI_ENV=prod`, strong JWT/evidence/enrolment secrets, a bootstrap token, pinned model public keys, `BNAI_REQUIRE_MTLS=true`, and TLS cert/key/client CA paths. Configure JSON arrays for `BNAI_ALLOWED_HOSTS` and pinned key paths. Use the `banknoteai` launcher so TLS client certificate verification is enforced. Protect keys with OS/container permissions and secret mounts. The example Compose environment is local development only.

Run one API worker until PostgreSQL concurrency tests qualify multiworker operation. Back up PostgreSQL and encrypted evidence/model volumes consistently. Escrow encryption keys separately. Export audit-head checkpoints to independent immutable storage. Restore into isolation and verify chain and object digests before cutover.

Configure outbound sync with `BNAI_SYNC_ENABLED=true`, `BNAI_CENTRAL_API_URL` and `BNAI_CENTRAL_API_TOKEN`. The remote principal must have SERVICE/ADMIN authorization. Flush via `/api/v1/sync/flush`; retries use exponential backoff and become DEAD at the configured attempt limit. Investigate dead events before operator-controlled replay. Receiver events are retained separately for downstream consumption. Use TLS and a stable service identity; automatic central token refresh and mTLS outbound client credentials remain deployment work.

Incident SOP: stop new captures if device/calibration or authenticity drift is suspected; preserve evidence and logs; disable affected device/profile; route notes to institutional review; roll back only to a verified approved model; verify audit continuity and replay backlog after recovery. Never overwrite the original decision or use the system to book transactions.

Release gates in PLAN and TEST_PLAN remain mandatory. Container artifacts and a passing development suite alone do not qualify banking production.
