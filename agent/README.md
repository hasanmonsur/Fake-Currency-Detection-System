# BankNoteAI Scanner Agent

Edge agent for taka scanners — full design in [`../AGENT_SOLUTION_PLAN.md`](../AGENT_SOLUTION_PLAN.md).
Captures **RGB_FRONT, RGB_BACK, UV, INFRARED, TRANSMITTED** (images) and
**MAGNETIC, THICKNESS** (numeric) from a scanner device, writes a local
capture bundle (`manifest.json` + `measurements.json` + `images/*`), analyses
centrally via the BankNoteAI capture API, receives live results over
WebSocket, and archives bundles over FTP (`.part` → rename).

Stdlib-only (Python ≥ 3.11). No third-party packages required.

## Quick start (simulated device, local central)

1. Start the central backend (see `../README.md`), sign in to the portal and
   enrol the scanner on the **Devices** page with all seven channels, or:

   ```powershell
   # login as an admin, then enrol (key is shown once)
   # POST /api/v1/devices/  {"name":"Counter 1 scanner","serial_number":"SIM-0001",
   #   "model":"simulated","location":"Motijheel",
   #   "channels":["RGB_FRONT","RGB_BACK","UV","INFRARED","TRANSMITTED","MAGNETIC","THICKNESS"]}
   ```

2. Run one simulated capture end-to-end:

   ```powershell
   $env:PYTHONPATH = "agent\src"
   $env:BNAI_AGENT_DEVICE_ID = "<enrolled device id>"
   $env:BNAI_AGENT_DEVICE_KEY = "<one-time device key>"
   $env:BNAI_AGENT_OPERATOR_USER = "admin"
   $env:BNAI_AGENT_OPERATOR_PASSWORD = "<operator password>"
   python -m banknote_agent --device simulated `
     --fixtures-dir backend\tests\fixtures\taka `
     --data-dir .\data
   ```

   Output: a JSON summary (decision result, bundle path, WebSocket messages)
   and a bundle under `data/done/<session_id>/`:

   ```
   manifest.json  measurements.json  images/RGB_FRONT.jpg ... TRANSMITTED.png
   ```

3. Retry anything a network failure left in `data/new/`:

   ```powershell
   python -m banknote_agent --retry-pending
   ```

## Options

| Flag / env | Default | Meaning |
|---|---|---|
| `--device` | `simulated` | `simulated` or `sdk-stub` (vendor adapter placeholder, fails loudly) |
| `--central-url` / `BNAI_AGENT_CENTRAL_URL` | `http://127.0.0.1:8000` | Central backend base URL |
| `--device-id`, `--device-key` | env `BNAI_AGENT_DEVICE_*` | Enrolled scanner identity |
| `--operator-user/password` | env `BNAI_AGENT_OPERATOR_*` | Operator account (JWT for captures) |
| `--profile-key` | `BDT:500:2023` | Currency profile for the session |
| `--data-dir` | `./data` | Spool root (`new/` pending, `done/` analysed) |
| `--count N` | `1` | Captures to run |
| `--no-ws` | off | Disable the WebSocket result channel (REST still authoritative) |
| `--ftp-host/port/user/password/dir` | env `BNAI_AGENT_FTP_*` | Bundle archival via FTP (passive, `.part` + rename) |
| `--fixtures-dir` | none | Replay real photos for RGB channels in the simulator |

## Tests

```powershell
python -m pytest agent\tests\test_agent.py -q
```
