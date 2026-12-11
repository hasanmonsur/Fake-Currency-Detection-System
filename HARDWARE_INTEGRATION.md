# Hardware integration

`banknoteai.hardware.CaptureDevice` defines readiness, declared channels, actual measurement capture and shutdown. `Measurement` binds channel, bytes, content type, timezone-aware acquisition time and calibration ID. `acquire_required` rejects missing capabilities, empty data, wrong channels and absent calibration metadata. There is no simulated driver in the production path.

RGB front/back, UV, infrared and transmitted-light image frames use the capture API. Device enrolment returns the secret once (the legacy response field is named `key_hash`, but contains the new secret only on enrolment). Supply that secret as `X-Device-Key` when starting a session. Later list responses do not expose it.

Magnetic and thickness channels exist in the abstraction, but their binary measurement encoding and verifier are vendor-specific and not implemented in the image upload endpoint. Do not encode arbitrary sensor values as images or infer these measurements from RGB. Non-RGB feature verifiers return UNAVAILABLE, blocking PASS if mandatory.

Before integrating a real driver: obtain the vendor SDK/protocol and authorized calibration targets; define illumination/exposure/focus and transport interlocks; validate timestamp/order and calibration; test unplug/reconnect/timeout/partial capture and error recovery; measure repeatability and qualification across specimen condition. Capture tests use generated geometric images only to validate transport, not note authenticity.
