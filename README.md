<div align="center">

# BankNoteAI

### Fake Currency Detection System — evidence-based banknote screening for banking counters

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![.NET](https://img.shields.io/badge/.NET-10-512BD4?logo=dotnet&logoColor=white)](https://dotnet.microsoft.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Backend tests](https://img.shields.io/badge/backend%20tests-236%20passing-brightgreen)](#validation)
[![Agent](https://img.shields.io/badge/scanner%20agent-7--channel-blue)](#scanner-agent)

An enterprise screening platform that captures a banknote across **seven physical channels**
(RGB front/back, UV, infrared, transmitted light, magnetic ink, thickness), analyses image and
sensor data with signed AI models, and returns an **evidence-based verdict** —
`PASS · REVIEW · SUSPECT · RESCAN · UNSUPPORTED · DEVICE_ERROR` — where missing mandatory
evidence can never pass a note.

Built for **Bangladeshi Taka** first (English/বাংলা portal, Bangla OCR, Taka denomination and
counterfeit screening), designed for any currency through data-driven profiles.

</div>

---

## Highlights

| Capability | Description |
|---|---|
| **Evidence-based decisions** | Deterministic decision engine: every mandatory feature must pass with confidence; missing/inconclusive evidence escalates to `REVIEW`/`RESCAN`, mandatory failure to `SUSPECT`. Fully reproducible from stored evidence. |
| **7-channel scanner agent** | Edge agent connects directly to the scanner, captures RGB/UV/IR/transmitted images plus magnetic & thickness readings, writes an atomic bundle (`manifest.json` + `measurements.json` + images with SHA-256), then analyses centrally. See [`AGENT_SOLUTION_PLAN.md`](AGENT_SOLUTION_PLAN.md). |
| **Central integration** | REST capture workflow, live results over **WebSocket** (`/api/v1/agent/ws`), bundle archival over **FTP** (`.part` + atomic rename), durable outbox sync downstream. |
| **Real BDT AI models** | Denomination classifier (98.8% held-out) and a multi-view genuine/counterfeit authenticity model trained on JaalTaka (0.9905 held-out note accuracy; 1.0000 after leakage de-duplication), plus a PaDiM anomaly screener. |
| **Signed model registry** | Ed25519-signed bundles, maker–checker activation, expiry/revocation/profile binding, rollback and instant suspend. AI never posts to a core banking system. |
| **Tamper-evident audit** | Hash-chained audit log, encrypted evidence store, per-device/per-user decision history. |
| **Operator portal** | ASP.NET Core Blazor (Server) management portal — EN/বাংলা toggle, camera capture, folder auto-ingest, teach-the-model OCR labelling, professional printable reports with header/footer on every table. |
| **Security built in** | RBAC (5 roles), JWT access/refresh rotation with revocation, login lockout, password policy, device enrolment with per-device keys, fail-closed defaults everywhere. |

## Architecture

```mermaid
flowchart LR
    DEV[Taka scanner<br/>7 channels] -->|vendor SDK / simulated| AGENT[BankNoteAI Agent<br/>edge PC]
    AGENT -->|capture bundles on disk| SPOOL[(Local spool<br/>new / done)]
    AGENT -->|REST capture workflow| CENTRAL[Central BankNoteAI]
    CENTRAL -->|WebSocket decision.result| AGENT
    AGENT -->|FTP bundle archive| DROP[Evidence drop]
    CENTRAL --- PIPE[Vision pipeline<br/>localisation · templates · ORB/SSIM<br/>models · OCR · sensor verifiers]
    CENTRAL --- ENG[Decision engine<br/>evidence gates]
    CENTRAL --- DB[(PostgreSQL<br/>decisions · audit · outbox)]
    CENTRAL --- REG[Signed model registry<br/>maker–checker]
    PORTAL[Blazor portal<br/>EN / বাংলা] --> CENTRAL
    CENTRAL -->|outbox sync| CBS[Central platform]
```

Clean Architecture backend: `domain` (decision engine, enums, profiles) → `application`
(services, maker–checker, model lifecycle) → `infrastructure` (SQLAlchemy, encrypted storage,
security) → `api` (FastAPI v1) and `vision` (OpenCV pipelines, ONNX/PatchCore/PaDiM runtimes, OCR).

## AI models (measured, not claimed)

| Model | Task | Data | Held-out result |
|---|---|---|---|
| `mobilenet_v3_small-bdt-denomination` | Taka denomination (9 classes) | Bangla-Money-Dataset (CC0) | **329/333 = 98.8%** on the dataset Testing split |
| `mobilenet_v3_small-bdt-authenticity` | Genuine vs counterfeit (per security-feature view, aggregated over 1–6 views) | JaalTaka (CC BY 4.0) — 802 genuine / 588 counterfeit notes, 500 & 1000 BDT | **0.9905** note accuracy raw (208/210); **1.0000** after excluding 46 flagged train near-duplicates (164/164); unchanged under ±15% exposure shift. External whole-note diagnostic: 0.858 — segment-trained weights must not be reused on whole-note photos |
| `mobilenet_v3_large-padim-research` | Unseen-abnormality screening | Genuine-only research training | Experimental evidence only; inconclusive by policy until independently validated |

Full measurement detail: [`reports/BDT_AUTHENTICITY_JAALTAKA.json`](reports/BDT_AUTHENTICITY_JAALTAKA.json),
[`reports/BCCID_EXTERNAL.json`](reports/BCCID_EXTERNAL.json),
[`reports/BDT_AUTHENTICITY_API_VERIFY.json`](reports/BDT_AUTHENTICITY_API_VERIFY.json),
[`MODEL_VALIDATION_REPORT.md`](MODEL_VALIDATION_REPORT.md).

> **Honest limits.** Screening only — never a commercial authentication claim. The authenticity
> model covers **500/1000 BDT only**, counterfeits come from a single source (RAB), and RGB
> captures cannot replace UV/IR/magnetic sensing. Commercial PASS remains gated behind
> [`PLAN.md`](PLAN.md) Phase 2 (authorized specimens + signed-off feature spec), Phase 3
> (qualified device) and Phase 9 (independent verification). Unknown designs always resolve
> to `UNSUPPORTED`.

## Quick start

**Prerequisites:** Python 3.12+, .NET 10 SDK, PostgreSQL 16 (or SQLite for unit tests).

```powershell
# 1) Backend
cd backend
python -m pip install -e ".[dev]"
banknoteai            # API on http://127.0.0.1:8000/docs
```

Create the first administrator via `POST /api/v1/auth/bootstrap` in the API docs
(min. 12-char password; set `BNAI_BOOTSTRAP_TOKEN` to restrict setup). A second
administrator is required for maker–checker operations (Users & access page).

```powershell
# 2) Portal (separate terminal)
cd portal
dotnet run --no-launch-profile --urls http://127.0.0.1:5080
```

Portal: http://127.0.0.1:5080 — sign in, then try **Analyze → Load sample taka image**,
or drop images into the auto-ingest watch folder (BDT:100:2023 fallback routing).

**Local PostgreSQL** (recommended): set `BNAI_POSTGRES_PASSWORD` and run
`python tools/setup_postgres.py --host localhost --port 5432 --user postgres`, or simply
`powershell -File tools/start-local.ps1` (add `-RestartApi` / `-RestartPortal` as needed).

## Scanner agent (quick demo)

The stdlib-only agent captures all seven channels from a (simulated) scanner, writes the
bundle, analyses centrally, receives the result over WebSocket and archives over FTP:

```powershell
$env:PYTHONPATH = "agent\src"
$env:BNAI_AGENT_DEVICE_ID = "<enrolled device id>"      # Devices page, 7 channels
$env:BNAI_AGENT_DEVICE_KEY = "<one-time device key>"
$env:BNAI_AGENT_OPERATOR_USER = "admin"
$env:BNAI_AGENT_OPERATOR_PASSWORD = "<operator password>"

python -m banknote_agent --device simulated `
  --fixtures-dir backend\tests\fixtures\taka `
  --data-dir .\data
# → data/done/<session_id>/{manifest.json, measurements.json, images/*}
# → decision printed (REST) + pushed over WebSocket; --retry-pending after outages
```

Details: [`agent/README.md`](agent/README.md) · Design: [`AGENT_SOLUTION_PLAN.md`](AGENT_SOLUTION_PLAN.md) ·
Hardware: [`HARDWARE_INTEGRATION.md`](HARDWARE_INTEGRATION.md)

## Project structure

```
backend/            FastAPI service (Clean Architecture)
  src/banknoteai/
    domain/         decision engine, enums, profiles, audit chain
    application/    authentication, acquisition, models, registry, sync, learning
    vision/         localisation/warp, templates, ORB/SSIM, ONNX runtimes, OCR
    hardware/       CaptureDevice contract (vendor adapters plug in here)
    api/v1/         auth, captures, decisions, devices, agent WebSocket hub, …
  tests/            236 backend tests (+2 skipped, env-gated)
portal/             ASP.NET Core Blazor management portal (EN/বাংলা)
agent/              Scanner edge agent (stdlib-only Python)
  src/banknote_agent/  device adapters, bundle writer, central/WS/FTP clients, CLI
  tests/            agent unit tests
tools/              trainers (denomination, authenticity), registration, verification
reports/            measured model reports (JSON)
```

## Key API surface

| Area | Endpoints |
|---|---|
| Auth & users | `/api/v1/auth/*`, `/api/v1/users/` (RBAC, lockout, rotation/revocation) |
| Screening | `POST /api/v1/decisions/analyze` (single image), `/analyze-multiview` (1–6 security views) |
| Scanner workflow | `/api/v1/captures/` session → frames per channel → measurements → complete → analyze |
| Live agent channel | `WS /api/v1/agent/ws` — `decision.result` push to the capturing device |
| Registry & models | `/api/v1/registry/profiles/*` (maker–checker proposals), `/api/v1/models/` (signed bundles) |
| Devices | `/api/v1/devices/` enrolment (one-time key), status, last-seen |
| Learning & OCR | `/api/v1/learning/samples`, `/api/v1/ocr/read` (PP-OCRv5 + English rec; Bengali via EasyOCR) |
| Sync & audit | `/api/v1/sync/*` outbox flush, `/api/v1/audit/assets` hash-chain verification |

OpenAPI: `http://127.0.0.1:8000/docs` once running.

## Validation

```powershell
cd backend;  python -m pytest;  python -m ruff check src tests
cd ../portal; dotnet build -c Release
python -m pytest agent/tests/test_agent.py -q
```

## Documentation

- [`PLAN.md`](PLAN.md) — commercial roadmap, phases and release gates
- [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`SRS.md`](SRS.md) · [`API_SPECIFICATION.md`](API_SPECIFICATION.md)
- [`AGENT_SOLUTION_PLAN.md`](AGENT_SOLUTION_PLAN.md) — scanner agent design (channels, bundles, WS/FTP)
- [`HARDWARE_INTEGRATION.md`](HARDWARE_INTEGRATION.md) — device families & qualification checklist
- [`BANGLADESH_TRAINING_GUIDE.md`](BANGLADESH_TRAINING_GUIDE.md) — capture → label → train → register → operate
- [`DEPLOYMENT_GUIDE.md`](DEPLOYMENT_GUIDE.md) · [`USER_MANUAL.md`](USER_MANUAL.md) · [`SECURITY_ARCHITECTURE.md`](SECURITY_ARCHITECTURE.md)
- [`DATABASE_DESIGN.md`](DATABASE_DESIGN.md) · [`DATASET_CONTRACT.md`](DATASET_CONTRACT.md) · [`TEST_PLAN.md`](TEST_PLAN.md)

## Data attribution & licences

- **JaalTaka** — *A benchmark dataset for detecting counterfeit Bangladeshi banknotes*,
  Data in Brief 2025, Mendeley Data DOI `10.17632/2m7wk5cy4c.2`, **CC BY 4.0**.
- **Bangladeshi Counterfeit Currency Image Dataset** — Mendeley DOI `10.17632/gzzz5nrvbn.1`, **CC BY 4.0**
  (external diagnostic only).
- **Bangla-Money-Dataset** — CC0-1.0 (denomination training).
- Code and documentation: all rights reserved by the contributors unless a file states otherwise.
  Never commit secrets, specimen images without rights, or signed-model private keys
  (`.local/`, `*.pem`, `.env` are git-ignored by design).

---

<div align="center">
<sub>BankNoteAI · Evidence-based banknote screening · Screening only — a qualified device, authorized specimens and independent verification gate any commercial claim.</sub>
</div>
