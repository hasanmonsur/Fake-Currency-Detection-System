# BankNoteAI Scanner Agent — Solution Plan

**Status:** P0 implemented (simulated device, capture bundles, central REST +
WebSocket + FTP, live end-to-end demo). Vendor-SDK adapters and pilot
qualification remain future phases (§10). This plan does not relax any
commercial gate in `PLAN.md`: no channel feature is trusted for a decision
until a qualified device, calibration procedure and authorized specimens
exist (PLAN Phases 2/3/9).

## 1. Objective and scope

Build a **scanner agent** that runs on the PC attached to a currency scanner
at a bank counter/branch and:

1. Connects **directly to the taka scanner device** and captures one note
   across all channels: `RGB_FRONT`, `RGB_BACK`, `UV`, `INFRARED`,
   `TRANSMITTED` (images) plus `MAGNETIC`, `THICKNESS` (numeric readings).
2. Writes a self-describing **data file + image files** bundle per note
   (offline evidence that survives network outages).
3. Integrates with the **central BankNoteAI system**: analysis over REST,
   live results over **WebSocket**, and bundle archival over **FTP**
   (SFTP in production, §6.4).
4. Analyses image + sensor data with the central **AI pipeline**
   (per-channel features routed to their own verifiers; never inferred
   across channels).

Out of scope: scanner firmware authentication, CBS posting (the engine
never posts transactions), and any PASS claim for a design/channel without
a qualified device and Phase-2 specification.

## 2. Solution overview

```mermaid
flowchart LR
    DEV[Taka scanner<br/>7 channels] -->|vendor SDK / USB / LAN| AGENT[BankNoteAI Agent<br/>edge PC]
    AGENT -->|capture bundle files| SPOOL[(Local spool<br/>manifest + images)]
    AGENT -->|REST: session, frames,<br/>measurements, analyze| CENTRAL[Central BankNoteAI<br/>FastAPI + pipeline + models]
    CENTRAL -->|WebSocket<br/>decision.result| AGENT
    AGENT -->|FTP/SFTP bundle<br/>atomic rename| ARCHIVE[Central evidence drop]
    CENTRAL -->|outbox sync| CBS[Central platform / CBS<br/>via existing sync, not agent]
    PORTAL[Blazor portal] --> CENTRAL
```

Design principles:

- **Agent is thin, central is smart.** Models, profiles and the decision
  engine live centrally; the agent captures, files, transports and shows
  results. Model updates never touch branch PCs.
- **Files first.** Every capture is written to disk as a bundle (§5) before
  any network call, so power/network loss never loses evidence.
- **One note = one session = one bundle**, content-addressed by SHA-256.
- **Zero-dependency agent** (Python ≥3.11 standard library only) so it runs
  on any branch PC; vendor adapters may add SDK dependencies behind the
  same interface.

## 3. Scanner device integration

The backend already defines the vendor-neutral contract
(`banknoteai.hardware.CaptureDevice`): `serial_number`, declared
`channels`, `status()`, `capture(channel) -> Measurement{channel, data,
content_type, acquired_at (tz-aware), calibration_id}`. The agent mirrors
this contract (§8) so a vendor adapter is a drop-in replacement for the
simulator.

| Device class | Integration reality | Agent adapter |
|---|---|---|
| Banknote sorter/counter (Glory USF, G+D ProNote/BPS, JetScan) | Authentication inside firmware; hosts get counts/results via vendor API; raw channel streams usually **not** exposed | Use only if the contract exposes raw frames/measurements; otherwise results-only mode (out of scope for evidence-based engine) |
| OEM validator modules (Masterwork NC7100/NC71CDS, ITL NV200/NV4000) | LAN/USB SDK + callbacks or REST; spectral/multi-channel data accessible | **Primary targets** for SDK adapters (P1) |
| Simulated device (this delivery) | Deterministic synthetic frames + measurements, no hardware | Development, training demos, CI, fault drills |

Adapter responsibilities: readiness/interlocks, single-note transport,
per-channel capture with calibration id, timezone-aware timestamps,
error mapping to `DeviceError`. Qualification remains per
`HARDWARE_INTEGRATION.md` (raw-data terms in writing, calibration
procedure, fault drills, repeatability on authorized specimens).

## 4. Channel matrix

| Channel | Kind | Agent capture | Central endpoint | Verified against |
|---|---|---|---|---|
| `RGB_FRONT` | image | frame file | `POST /captures/{id}/frames?channel=RGB_FRONT` | templates, classifiers (denomination, authenticity views), OCR |
| `RGB_BACK` | image | frame file | frames endpoint | templates/OCR on back |
| `UV` | image | frame file | frames endpoint | UV template features on the UV frame only |
| `INFRARED` | image | frame file | frames endpoint | IR template features on the IR frame only |
| `TRANSMITTED` | image | frame file | frames endpoint | transmitted-light features on that frame only |
| `MAGNETIC` | numeric | measurement JSON | `POST /captures/{id}/measurements` | named-field range bands (e.g. `peak`) |
| `THICKNESS` | numeric | measurement JSON | measurements endpoint | named-field range bands (e.g. `mean_um`) |

Missing channel ⇒ its features are `UNAVAILABLE`; mandatory missing
evidence can never produce `PASS` (decision-engine gates). Numeric
readings are stored as encrypted JSON evidence — never encoded as fake
images and never derived from RGB.

## 5. Capture bundle (data file + image files)

Written locally before any network activity, atomically (temp dir → rename):

```
data/
  spool/
    new/<session_id>/            # in-flight / failed (retryable)
      manifest.json              # data file: identity, device, channels, hashes
      measurements.json          # MAGNETIC/THICKNESS values + calibration ids
      images/
        RGB_FRONT.png  RGB_BACK.png  UV.png  INFRARED.png  TRANSMITTED.png
    done/<session_id>/           # central-analyzed (+ FTP archived when enabled)
```

`manifest.json` (schema `banknoteai-agent/bundle@1`):

```json
{
  "schema": "banknoteai-agent/bundle@1",
  "session_id": "20261212T143022-<uuid8>",
  "captured_at": "2026-12-12T14:30:22+06:00",
  "device": {"serial_number": "SIM-0001", "model": "simulated", "adapter": "simulated"},
  "profile_key": "BDT:500:2023",
  "channels": {
    "RGB_FRONT": {"file": "images/RGB_FRONT.png", "sha256": "…", "content_type": "image/png",
                  "calibration_id": "SIM-CAL-001", "acquired_at": "…"},
    "MAGNETIC": {"measurement_file": "measurements.json", "field": "MAGNETIC",
                 "calibration_id": "SIM-CAL-001", "acquired_at": "…"}
  },
  "measurements": {"MAGNETIC": {"peak": 41.2, "rms": 3.4}, "THICKNESS": {"mean_um": 92.0}},
  "central": {"session_id": null, "decision_id": null, "result": null}
}
```

Rules: SHA-256 per file recorded at write time and re-verified before
upload; measurements live only in `measurements.json` (also merged into
the manifest for convenience); no secrets (device key/JWT) ever written
into a bundle; retention by age/size policy (P2) with `done/` ageing to
archive/delete — bundles are evidence, never silently dropped while in
`new/`.

## 6. Central integration

### 6.1 Enrolment (once per scanner)

1. Admin enrols the device in the portal (Devices page) or
   `POST /api/v1/devices/` declaring its 7 channels; the one-time API key
   is shown once.
2. Agent config (§8) receives `device_id` + `device_key` + an operator
   account (JWT for capture endpoints; dedicated per-branch operator
   recommended). Keys live in environment/config, never in bundles.

### 6.2 Live session flow (REST)

1. `POST /api/v1/captures/` `{device_id, profile_key}` + `X-Device-Key`
   header + operator JWT → session id.
2. For each image channel: `POST /captures/{id}/frames?channel=…`
   (multipart). For numeric channels:
   `POST /captures/{id}/measurements` `{channel, values, calibration_id}`.
3. `POST /captures/{id}/complete` — central rejects sessions missing the
   profile's required channels.
4. `POST /captures/{id}/analyze` — runs the full pipeline (template,
   classifier, anomaly, authenticity multi-view where views are supplied,
   OCR, per-channel sensor verifiers) and returns the evidence-based
   decision (`PASS/REVIEW/SUSPECT/RESCAN/UNSUPPORTED/DEVICE_ERROR`).
5. The same result is pushed to the agent over WebSocket (§6.3); the REST
   response remains authoritative if the socket is down.

Duplicates are rejected centrally (one frame/measurement per channel per
session), so agent retries after a timeout must first check session state
rather than blindly re-uploading (P1 hardening; simulator flow is
single-attempt with spool retention).

### 6.3 WebSocket (`/api/v1/agent/ws`)

Authenticated with the device key (header preferred; `device_key` query
fallback for clients that cannot set upgrade headers). JSON frames:

| Direction | Type | Payload |
|---|---|---|
| server→agent | `agent.connected` | device id, serial, status |
| agent→server | `agent.hello` | declared channels → `agent.hello_ack` |
| agent→server | `agent.ping` | → `agent.pong` |
| agent→server | `agent.status` | free-form status → `agent.status_ack` |
| server→agent | `decision.result` | session id + decision id/result/score/profile |
| server→agent | `error` | detail (unknown message types) |

Push is best-effort: offline agents miss it and rely on REST. The agent
also uses the socket to prove liveness and to receive results without
polling.

### 6.4 FTP bundle archival

After (or independent of) analysis, the agent uploads the bundle directory
to the central evidence drop:

```
<ftp_root>/<device_serial>/<session_id>/manifest.json
<ftp_root>/<device_serial>/<session_id>/measurements.json
<ftp_root>/<device_serial>/<session_id>/images/<CHANNEL>.<ext>
```

Uploads go to `<name>.part` then rename to the final name, so central
consumers never see partial bundles. FTP is plaintext: acceptable only on
trusted branch LANs for P0/P1 pilots; production must use **SFTP**
(same layout/rename semantics) or FTP over explicit TLS (FTPS) — tracked
in §10. The central database + encrypted evidence store remain the system
of record for decisions; FTP is an archival/transport copy.

### 6.5 Security

Per-device secrets hashed at rest; operator JWT via normal login/refresh;
every frame/measurement content-addressed and encrypted centrally;
ingestion audit-logged (hash-chained). Production: TLS everywhere
(`BNAI_REQUIRE_MTLS` path exists centrally), SFTP/FTPS, device-key
rotation procedure, agent config file ACLs. The agent never posts to CBS;
central outbox sync owns downstream publishing.

## 7. AI analysis mapping

Central pipeline per feature **only on its own channel**: RGB template/
classifier/OCR features on `RGB_FRONT`/`RGB_BACK`; UV/IR/transmitted
template features on their frames; magnetic/thickness features range-check
the named measurement field. Models are signed registry bundles
(classifier, anomaly, authenticity) bound to profiles; unknown designs
resolve to `UNSUPPORTED`. Multi-view authenticity (JaalTaka segment views)
enters via the multiview endpoint today and via agent segment capture in
P3 — whole-note photos must not be substituted for segment views.

## 8. Agent runtime

Package `agent/` (stdlib-only), entry `python -m banknote_agent`:

```
banknote_agent/
  channels.py    channel constants (image vs numeric)
  device.py      CaptureDevice contract + SimulatedDevice + SdkStubDevice
  simulator.py   deterministic synthetic frames/measurements (PNG encoder)
  bundle.py      bundle writer (manifest/images/measurements, atomic)
  central.py     REST client (login, session, frames, measurements, analyze)
  wsclient.py    minimal RFC 6455 WebSocket client (stdlib socket)
  ftp.py         FTP bundle uploader (.part + rename, passive mode)
  agent.py       orchestrator: capture → bundle → central → WS → FTP → spool states
  __main__.py    CLI
```

Config via environment (defaults in parentheses):
`BNAI_AGENT_CENTRAL_URL` (http://127.0.0.1:8000), `BNAI_AGENT_DEVICE_ID`,
`BNAI_AGENT_DEVICE_KEY`, `BNAI_AGENT_OPERATOR_USER`,
`BNAI_AGENT_OPERATOR_PASSWORD`, `BNAI_AGENT_PROFILE_KEY` (BDT:500:2023),
`BNAI_AGENT_DATA_DIR` (./data), `BNAI_AGENT_FTP_HOST/PORT/USER/PASSWORD/DIR`,
`BNAI_AGENT_WS` (1 = connect). CLI flags override env.
Run modes: `--once` (default single capture), `--count N`, `--retry-pending`
(re-drive spooled bundles), `--device simulated|sdk-stub`.

Deployment: branch PC as a Windows service (WinSW/NSSM wrapper) or systemd
unit; restart-on-failure; spool on local disk; log to stdout/service log.
Docker variant is optional (device access makes bare-metal simpler).

## 9. Testing and qualification

- **P0 (this delivery):** agent unit tests (bundle format/hashes,
  simulator contract, WS framing, FTP against a fake transport, spool
  states) + backend hub tests + live simulated end-to-end run against the
  local central (all 7 channels, decision returned, bundle on disk).
- **Fault drills:** unplug mid-capture, network drop after frames,
  duplicate upload, stale calibration, expired device key, FTP failure
  (bundle stays in `new/` and retries), WS drop (REST still authoritative).
- **Pilot qualification (PLAN Phase 9):** vendor raw-data terms,
  calibration targets per channel, repeatability across note condition,
  per-channel operating points on authorized specimens only, latency at
  counter throughput.

## 10. Phased roadmap

| Phase | Deliverable | Acceptance |
|---|---|---|
| **P0 — Agent skeleton (done)** | Simulator device, bundle writer, REST/WS/FTP transports, spool, central WS hub, live simulated E2E | One-command simulated capture returns a central decision; bundle files + hashes on disk; WS push received |
| P1 — Vendor SDK adapter | NC71CDS/ITL-class adapter behind `CaptureDevice`; session-state-aware retries | Real device captures all 7 channels into bundles; qualification checklist §9 started |
| P2 — Transport hardening | SFTP/FTPS, TLS + mTLS, key rotation, bundle retention policy, service packaging | Security review; FTP only on trusted LAN or disabled |
| P3 — Segment-view capture | Agent captures security-feature segment views for authenticity multi-view analysis | Live multiview decision from agent-originated views |
| P4 — Qualified pilot (PLAN Phases 3/9/10) | Authorized specimens, signed-off BDT feature spec, per-channel thresholds | Independent verification report; no commercial PASS claim before sign-off |
| P5 — Throughput | Device-side pre-screening/classification for sorter-class volumes (hundreds/min) | Measured latency budget met without weakening evidence gates |

## 11. Risks and open items

- **Vendor raw-data access** is the critical path (sorters that verify
  internally cannot feed the evidence engine).
- **Calibration** discipline per channel/device; measurements without a
  calibration id are rejected centrally by design.
- **FTP is plaintext** — pilot-only on trusted LANs; SFTP/FTPS is the
  production requirement, not an optional extra.
- **Throughput:** the central pipeline is ~seconds/note; high-volume
  sorting needs device-side pre-screening (P5), never a weakened engine.
- **Specimens:** no BDT channel thresholds exist until PLAN Phase 2/3
  completes; until then non-RGB features stay `UNAVAILABLE` and borderline
  notes escalate to humans — by design, not by omission.
