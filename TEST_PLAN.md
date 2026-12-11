# Test plan

Run the backend suite using `python -m pytest` from `backend`; run `python -m ruff check src tests` and `python -m ruff format --check src tests migrations`. Build the portal using `dotnet build`.

Automated gates cover mandatory evidence, hard-gate precedence, missing confidence and duplicate evidence, bootstrap restriction, login/refresh/logout, live account disablement, role checks, dashboard routing, upload bounds, device credentials, capture channel/lifecycle checks, maker-checker, disabled registry behavior, encryption tampering, path traversal and durable sync behavior. Generated test images are transport fixtures only.

Migration validation uses an isolated database: upgrade head, compare metadata, downgrade base, upgrade head. Never run destructive migration tests against the working database. Existing local databases made with create_all require schema comparison and `alembic stamp` only after verified equivalence and a backup.

Manual portal acceptance: login and sign out; verify role navigation; upload an authorized RGB specimen; inspect result/reasons; ensure operator ownership and redaction; review eligible decisions; approve/reject with a different administrator; inspect device/model/audit records. Test narrow viewports, keyboard navigation, API errors and token expiry.

Outstanding production gates include PostgreSQL concurrent writers, receiver races, real device/SDK fault injection, adversarial decompression/memory limits, mTLS handshakes and certificate revocation, vulnerability scan, sustained CPU/memory/load budgets, restore drill, independent ML accuracy, and cross-browser interactive accessibility testing.
