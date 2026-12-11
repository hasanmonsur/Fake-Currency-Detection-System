# Security architecture

Passwords use Argon2. Device secrets and refresh tokens are hashed at rest. JWT issuer/audience/type and expiration are validated; authorization reloads the active account and its role from the database. Refresh rotation revokes the previous refresh token. Logout revokes the supplied refresh token; an already issued access token remains valid until expiration unless the account is disabled.

Bootstrap creates only the first admin; production requires a separate setup token. Restrict initial provisioning to an isolated maintenance network. Account creation is admin-only and audited. Concurrent first-user provisioning still requires operational serialization. Rate limits and identity-provider integration are deployment responsibilities pending qualification.

Maker-checker prevents self-approval and applies change, approval state and audit in one transaction. PostgreSQL approval rows are locked. Operators see only their own decisions with feature diagnostics/storage references removed. Profile internals and audit access require elevated roles.

AES-GCM encrypts evidence with per-object random nonces and SHA-256 associated data. Storage keys are confined to the configured root. Encryption master keys require secret-store custody and a tested rotation/migration procedure. Model signatures use pinned Ed25519 public keys; artifact digest and signature are rechecked before CPU runtime loading. An unreadable model becomes unavailable, never fabricated evidence.

Run the `banknoteai` entry point with TLS certificate, key and trusted client CA paths when mTLS is enabled. Uvicorn requires client certificates. Running arbitrary `uvicorn` commands bypasses launcher TLS configuration and is prohibited in production. A production ingress alternative requires explicit certificate validation and an independently reviewed network boundary; forwarded certificate headers are not trusted by this application.

Audit events form a digest chain. This detects changes relative to an externally preserved head; it cannot protect against a privileged actor rewriting the entire chain and its head. Export/checkpoint the head to independent immutable storage. Production release also requires secret scanning, penetration tests, upload/decompression resource limits at ingress, load testing, backup/restore drills and PostgreSQL concurrency tests.
