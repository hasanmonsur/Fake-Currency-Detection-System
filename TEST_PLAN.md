# Test plan

Run the backend suite using `python -m pytest` from `backend`; run `python -m ruff check src tests` and `python -m ruff format --check src tests migrations`. Build the portal using `dotnet build`.

Automated gates cover mandatory evidence, hard-gate precedence, missing confidence and duplicate evidence, bootstrap restriction, login/refresh/logout, live account disablement, role checks, dashboard routing, upload bounds, device credentials, capture channel/lifecycle checks, maker-checker, disabled registry behavior, encryption tampering, path traversal and durable sync behavior. Generated test images are transport fixtures only.

Migration validation uses an isolated database: upgrade head, compare metadata, downgrade base, upgrade head. Never run destructive migration tests against the working database. Existing local databases made with create_all require schema comparison and `alembic stamp` only after verified equivalence and a backup.

Manual portal acceptance: login and sign out; verify role navigation; upload an authorized RGB specimen; inspect result/reasons; ensure operator ownership and redaction; review eligible decisions; approve/reject with a different administrator; inspect device/model/audit records. Test narrow viewports, keyboard navigation, API errors and token expiry.

The 28 cases in `backend/tests/test_taka_images.py` use eight unmodified user-supplied taka images stored under `backend/tests/fixtures/taka`. Run them with `python -m pytest tests/test_taka_images.py`. They verify fixture checksums and dimensions, original-resolution quality gates after resizing, unsupported BDT uploads, encrypted evidence round trips, persisted decisions/outbox/audit, rejection of truncated headers without persistence, dark/glare/blur RESCAN outcomes and missing-model REVIEW on a larger image. No genuine/counterfeit labels or approved BDT registry entries are added. The manifest makes the tests independent of the original Windows folder.

`backend/tests/test_postgres.py` is an opt-in real PostgreSQL integration test. Set `BNAI_TEST_POSTGRES_URL` to enable it. It creates a unique `bnai_test_<uuid>` schema, exercises bootstrap/login, registry seeding, dashboard queries, refresh rotation, sync idempotency and audit verification, then drops only that schema. Without the variable it is explicitly skipped. Local configuration files are excluded from all test Settings instances, so workstation database/bootstrap secrets do not alter the unit tests.

Outstanding production gates include PostgreSQL concurrent writers, receiver races, real device/SDK fault injection, adversarial decompression/memory limits, mTLS handshakes and certificate revocation, vulnerability scan, sustained CPU/memory/load budgets, restore drill, independent ML accuracy, and cross-browser interactive accessibility testing.
