# Auto-ingest plan — automatic currency-note analysis pipeline

## Goal
Currency-note images arriving in a watched folder (scanner/device drops,
operator uploads, batch captures) are analyzed **automatically and continuously**:
processed once, decided by the existing evidence pipeline, stored with full
audit/evidence, and shown in a per-device results panel for the signed-in user.
No manual clicking per note.

## Flow
1. **Watch** — backend scheduler (FastAPI lifespan task, `BNAI_AUTO_INGEST_ENABLED`)
   polls `BNAI_WATCH_DIR` every `BNAI_AUTO_INGEST_INTERVAL_SECONDS` (default 60).
2. **Route** — when OCR is enabled (`BNAI_ENABLE_OCR=true`), each image is
   OCR-read (Bengali + Latin) and routed to the best *enabled* profile for
   its detected currency/denomination (`application/profile_routing.py`):
   exact currency+denomination match first, then same-currency profile,
   then the configured `BNAI_AUTO_PROFILE_KEY` fallback. Tied/absent signals
   and OCR failures fall back — routing never guesses between currencies and
   never uses filenames. The scan summary reports per-profile counts and
   routing bases (`exact` / `currency` / `fallback`); each decision also
   stores the detected currency/denomination, basis and signals in its
   context, shown as “Profile routing (OCR)” in the details view.
3. **Dedupe** — SHA-256 per file; if a decision already exists for
   (image_sha256, routed profile), the file is skipped. Restarts are safe.
4. **Analyze** — each new image goes through the exact production path
   (`AuthenticationService.analyze_upload`): encrypted evidence storage,
   vision pipeline (templates + active signed models), deterministic decision
   engine, audit chain + outbox. Nothing is auto-PASSed in screening mode;
   routing only chooses which profile evaluates the note.
5. **Attribute** — decisions carry the auto-ingest device (`AUTO-INGEST-01`,
   auto-enrolled) and the service operator account, so the panel can filter
   per device and per user.
6. **Display** — portal *Auto Analysis* page: device selector, verdict filter,
   live counts, table + full details/replay for any row, optional 15 s
   auto-refresh while the page is open.

## Security posture
- Scheduler runs in-process under the same auth/audit rules; every analyzed
  image produces the same `decision.created` audit event as a manual capture.
- Watch folder is operator-controlled deployment config (never user input);
  only image extensions are read, size-capped by the normal upload limits.
- Fail-closed: undecodable files are counted as errors and skipped; crashes
  in one file never stop the loop or corrupt other decisions.
- A dedicated low-privilege service account should be used for
  `BNAI_AUTO_USER_USERNAME` in production (locally defaults to `admin`).

## Rollout
- [x] Backend scheduler + dedupe + device attribution (`application/auto_ingest.py`)
- [x] Decisions list `device_id` filter (API + portal)
- [x] Portal Auto Analysis page (per-device, per-user visibility, auto-refresh)
- [x] Tests: service scan/dedupe, API filter, portal build checks
- [ ] Production hardening: dedicated service account provisioning, watch-folder
      virus/content scanning by the OS, alerting on error-rate spikes,
      throughput scaling (batch devices / queue workers) — tracked in PLAN Phase 8.

## Configuration
| Setting | Default | Meaning |
|---|---|---|
| `BNAI_AUTO_INGEST_ENABLED` | `false` | master switch |
| `BNAI_WATCH_DIR` | _(unset)_ | folder to poll for note images |
| `BNAI_AUTO_INGEST_INTERVAL_SECONDS` | `60` | poll interval |
| `BNAI_AUTO_PROFILE_KEY` | `BDT:100:2023` | fallback profile when OCR routing is off or detects no currency; with OCR enabled each image is auto-routed to the best enabled profile for its detected currency/denomination (BDT scaffolds v0.1.0 until Phase 2; registry contains BDT profiles only (INR profiles removed)) |
| `BNAI_AUTO_DEVICE_SERIAL` | `AUTO-INGEST-01` | device identity stamped on decisions |
| `BNAI_AUTO_USER_USERNAME` | `admin` | operator account the pipeline runs as |
