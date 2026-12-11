# Database design

SQLAlchemy metadata in `backend/src/banknoteai/infrastructure/db/models.py` is the schema source. Alembic revisions version schema changes.

| Tables | Purpose |
|---|---|
| users, refresh_tokens | Hashed passwords, roles, account state, authentication version, forced password change, refresh rotation/revocation |
| devices | Unique serial, supported channels, hashed device key, availability |
| capture_sessions, capture_frames | Operator/device ownership and channel evidence |
| decisions | Immutable machine outcome, profile/policy versions, evidence, quality, decision-context snapshot (for exact replay) and separate review disposition |
| currency_profiles | Unique design key, version, JSON payload, checksum and approval |
| model_versions | Unique name/version, signed manifest, artifact digest, activation history |
| approval_requests | Maker/checker state and proposed payload |
| audit_events, audit_chain_state | Ordered digest chain and serialized head |
| outbox_messages | Unique idempotency key, payload, retry state, terminal failures |
| evidence_objects | Content-addressed encrypted object metadata |

SQLite foreign keys are enabled. PostgreSQL row locking is required for multiworker audit/outbox concurrency qualification. Back up the database together with encrypted object storage and escrow encryption keys separately. Retention and deletion policies must preserve audit referential integrity.
