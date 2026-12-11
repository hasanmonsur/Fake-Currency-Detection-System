# Requirements and acceptance criteria

- PASS requires all mandatory evidence, sufficient confidence, approved profile, complete acquisition, acceptable quality and available device.
- REVIEW and SUSPECT require supervisor disposition without rewriting the original machine result.
- RESCAN requests another capture; UNSUPPORTED identifies unknown/disabled designs; DEVICE_ERROR blocks broken or offline devices.
- Administrators propose registry and signed model changes. A different administrator approves them. Audit, change and outbox persistence must be transactional.
- Operators read their own decisions. Supervisors and auditors have authorized cross-operator visibility. Detailed feature diagnostics are restricted.
- Persist offline decisions locally; retry delivery with bounded backoff and retain terminal failures for intervention.
- Bound uploads, reject malformed images, protect credentials, encrypt evidence, verify model signatures and record versioned decision inputs.
- Hardware and model readiness require measured qualification. A deployable scaffold alone is insufficient for production release.
