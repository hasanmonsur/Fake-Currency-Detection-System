# API specification

The generated `backend/openapi.json` describes exact request and response fields. Interactive docs are at `/docs`; public health is `/health`. JWT access tokens use the HTTP Authorization Bearer scheme. Responses use 401 for missing/invalid credentials and 403 for role denial; validation uses 422. Domain failures on command routes currently return 400, missing resources 404 and duplicate bootstrap/user conflicts 409. Upload errors may return 413 or 415.

| Prefix | Operations |
|---|---|
| /api/v1/auth | Bootstrap first admin, login, rotate refresh, logout, current user |
| /api/v1/users | Admin-only account listing and creation |
| /api/v1/decisions | Analyze multipart RGB image, list/filter/page, detail, dashboard, supervisor review |
| /api/v1/captures | Start device-authenticated session; upload channel frames; complete; analyze |
| /api/v1/registry | List profile summaries; authorized detail; propose version changes |
| /api/v1/approvals | List changes; decide with a distinct checker |
| /api/v1/devices | Enrol, authenticate, list and change availability |
| /api/v1/models | Upload separate signed manifest/artifact, inspect versions, approve activation, rollback |
| /api/v1/audit | Authorized event listing and chain verification |
| /api/v1/sync | Flush durable outbox; receive idempotent events |

Analyze accepts query `profile_key` and multipart `file`. Uploads are bounded before decoding. An unknown profile produces UNSUPPORTED for a valid image. Capture sessions enforce owner, device capabilities, channel uniqueness and required channels. Current production-verifier implementations process RGB only; other channels remain unavailable until a qualified adapter exists.

Model registration accepts multipart `manifest` and `artifact`, with query `signature` containing the Ed25519 signature over canonical manifest JSON excluding `signature`. Manifest must bind `artifact_sha256`. Registration creates an approval. `/models/activate/{model_id}` uses the same checker workflow as `/approvals/{id}/decide`.

Sync delivery sends `Idempotency-Key`. Receiver persists payload/digest and returns success for identical retries; a key reused with a different sender/payload returns 409. The receiver stores events for downstream processing; it does not automatically merge them into local decision records.
