# API specification

The generated `backend/openapi.json` describes exact request and response fields. Interactive docs are at `/docs`; public health is `/health`. JWT access tokens use the HTTP Authorization Bearer scheme. Responses use 401 for missing/invalid credentials and 403 for role denial; validation uses 422. Domain failures on command routes currently return 400, missing resources 404 and duplicate bootstrap/user conflicts 409. Upload errors may return 413 or 415.

| Prefix | Operations |
|---|---|
| /api/v1/auth | Bootstrap first admin, login, rotate refresh, logout, current user |
| /api/v1/users | Admin directory search/filter/pagination; role catalogue; creation/detail/update; password reset and session revocation |
| /api/v1/decisions | Analyze multipart RGB image, list/filter/page, detail, dashboard, supervisor review, evidence replay |
| /api/v1/captures | Start device-authenticated session; upload channel frames; complete; analyze |
| /api/v1/registry | List profile summaries; authorized detail; propose version changes |
| /api/v1/approvals | List changes; decide with a distinct checker |
| /api/v1/devices | Enrol, authenticate, list and change availability |
| /api/v1/models | Upload separate signed manifest/artifact, inspect versions, approve activation, rollback |
| /api/v1/audit | Authorized event listing and chain verification |
| /api/v1/sync | Flush durable outbox; receive idempotent events; inspect/requeue dead-lettered messages |

Analyze accepts query `profile_key` and multipart `file`. Uploads are bounded before decoding. An unknown profile produces UNSUPPORTED for a valid image. Capture sessions enforce owner, device capabilities, channel uniqueness and required channels. Current production-verifier implementations process RGB only; other channels remain unavailable until a qualified adapter exists.

`GET /api/v1/decisions/{id}/replay` (decision:read) re-runs the deterministic decision engine over the decision's persisted evidence and decision-context snapshot (device status, quality, acquisition completeness, screening authorisation) and reports whether result, evidence score and reason codes reproduce exactly. Replay is read-only apart from an audit event; current profile/policy drift is reported separately. Decisions stored before context snapshots existed return `replayable: false` instead of a reconstruction.

Model registration accepts multipart `manifest` and `artifact`, with query `signature` containing the Ed25519 signature over canonical manifest JSON excluding `signature`. Manifest must bind `artifact_sha256`. Registration creates an approval. `/models/activate/{model_id}` uses the same checker workflow as `/approvals/{id}/decide`. A signed manifest may declare `expires_at` (ISO-8601) and `revoked: true`; expiry and revocation are re-checked at registration, activation, rollback and every runtime load, and an untrained (`training_status: UNTRAINED`) or digest-mismatched bundle is rejected. A manifest may also bind one `profile_key`; a binding to a profile absent from the approved registry fails closed at the same points. In staging/production, commercial activation remains blocked pending independent qualification.

Sync delivery sends `Idempotency-Key`. Receiver persists payload/digest and returns success for identical retries; a key reused with a different sender/payload returns 409. The receiver stores events for downstream processing; it does not automatically merge them into local decision records. Messages that exhaust the retry budget become DEAD; `GET /sync/dead-letter` (ADMIN/SUPERVISOR/AUDITOR/SERVICE) lists them without payloads, and `POST /sync/dead-letter/{id}/requeue` (ADMIN/SERVICE) returns one to the pending queue with a fresh attempt budget. Requeue is audited; the idempotency key is unchanged, so central de-duplication still applies.

User directory GET returns `{items, total, limit, offset}` with optional `search`, `role` and `active` filters. POST defaults `must_change_password` to true. PATCH `/{id}` accepts only `email`, `role` and `active`; explicit null/unknown fields are rejected. Usernames are immutable, creation normalizes usernames/emails, and duplicates are checked case-insensitively. Account changes are audited; credentials/hashes are never included in user responses or audit payloads. New/reset passwords require 12–128 characters.

POST `/users/{id}/password` resets another user's password and forces a change at next sign-in. POST `/users/{id}/revoke-sessions` invalidates all sessions. POST `/auth/password` requires `current_password` and `new_password`, invalidates other tokens and returns a new token pair. `/auth/me` returns the current role, permission set, contact metadata and password-change requirement. A forced-change session may only access `/auth/me`, `/auth/password`, refresh and logout until the password is changed.

All protected routes use the central permission catalogue. Role/status/password/session-revocation updates increment an account token version and revoke refresh records; both access and refresh checks reject stale versions. Permission denial is 403, revoked/inactive sessions 401, missing users 404, duplicate accounts 409 and account-policy violations 400. JWT role/permission claims do not override the current database account.
