# Hardware integration

## Short answer

Yes — commercial devices exist that capture every channel in `CaptureChannel`
(RGB front/back, UV, infrared, transmitted light, magnetic, thickness) in one
pass. Two families matter for this platform:

| Family | Examples | Sensors | Host integration reality |
|---|---|---|---|
| Banknote sorters / counters | Glory USF-50/51/52, G+D ProNote & BPS, Cummins Allison JetScan | CIS visible + IR both sides, magnetic line sensor, thickness/profile sensor, serial capture | Authentication runs **inside the device firmware** with licensed currency data. Hosts get counts/results/serials over vendor APIs (USB/LAN/RS-232); raw per-channel streams are generally not exposed. |
| OEM validator modules | Masterwork NC7100/NC71CDS, Innovative Technology NV200 Spectral / NV4000 | CIS (RGB/IR), transmission, UV, magnetic; spectral note imaging | **SDK/REST integration exists** (NC71CDS: LAN + SDK control APIs and callbacks; ITL: SSP/eSSP plus a high-level .NET Core REST API). These are the realistic integration targets when our own decision engine must see channel data. |
| Central-bank standards | ECB CDI2 (Common Detector Interface) | Detector units with measurement + evaluation units over Ethernet/POWERLINK | Standardised detector fusion for central-bank sorters; relevant only at that scale. |

The important consequence: a sorter that “verifies internally” cannot feed our
evidence-based engine unless the vendor contract/SDK exposes the underlying
measurements or images. Device selection therefore starts with the vendor's
data-access terms, not the sensor list.

## How this system integrates a device

1. **Enrol** the device (`POST /api/v1/devices/`, `device:manage`). The
   one-time API key is returned once; the portal shows it in a save-now banner.
   Enrolment declares the channels the device can deliver.
2. **Start a capture session** (`POST /api/v1/captures/` with the device key in
   `X-Device-Key`, an operator JWT, device id, and profile key).
3. **Deliver channels for that one note/session:**
   - Image channels (`RGB_FRONT`, `RGB_BACK`, `UV`, `INFRARED`, `TRANSMITTED`):
     `POST /captures/{session}/frames?channel=...` multipart image, one frame
     per channel, device must declare the channel, duplicates rejected.
   - Numeric channels (`MAGNETIC`, `THICKNESS`):
     `POST /captures/{session}/measurements` JSON
     `{channel, values: {<field>: <number>, ...}, calibration_id}`.
     Magnetic/thickness readings are stored as encrypted JSON evidence —
     never encoded as fake images and never inferred from RGB.
4. **Complete** the session (required profile channels must be present), then
   **analyze**. The pipeline verifies each declared feature **only against its
   own channel**: UV/IR/transmitted image features match templates against
   that channel's frame; magnetic/thickness features range-check the named
   measurement field against the profile band. A missing channel makes its
   features `UNAVAILABLE`, and mandatory missing evidence can never produce
   `PASS` (decision engine gates: `REVIEW`/`RESCAN` instead).

Device adapters for vendor SDKs implement `banknoteai.hardware.CaptureDevice`
(readiness, declared channels, `capture(channel) -> Measurement` with
timezone-aware timestamp and calibration id). `acquire_required` rejects
unready devices, unsupported/mismatched channels, empty data, and missing
calibration. There is no simulated driver in the production path.

## Security properties

- Device identity: per-device secret (hashed at rest), presented at session
  start; enrolment is admin/supervisor-only and audited.
- One note per session; one frame/measurement per channel per session —
  replayed or substituted channel data is rejected by uniqueness.
- Every frame/measurement is content-addressed (SHA-256) and stored encrypted;
  digest is re-verified on read. Ingestion is audit-logged (hash-chained).
- Production deployments can additionally require mTLS
  (`BNAI_REQUIRE_MTLS`, TLS settings in `Settings`) and should terminate
  device traffic only on trusted networks.
- The AI engine never posts financial transactions to a core banking system;
  a `SUSPECT` outcome is an operational escalation signal, not a legal
  determination.

## Qualification checklist before trusting any device

1. Vendor SDK/protocol and raw-data access in writing; firmware and currency
   dataset versions recorded.
2. Calibration targets/procedure per channel; calibration ids bound to
   sessions (already enforced for measurements).
3. Illumination/exposure/focus and transport interlocks; single-note,
   correct-side, partial/collage rejection.
4. Fault drills: unplug/reconnect, timeout, duplicate frames, stale
   calibration, expired device certificate/key rotation.
5. Repeatability across specimen condition (wear, soil, folds) and devices;
   per-channel operating points validated on authorized specimens only.
6. Latency/memory measured on the target CPU (the reference pipeline is
   ~2.4 s/note unoptimised); sorter-class throughput (hundreds/min) requires
   the device-side pre-screening use case, not this software path.

Until a qualified device and profile bands exist for a design, its
non-RGB features stay `UNAVAILABLE` and borderline notes escalate to humans —
by design, not by omission.
