# Phase 1 dataset-governance contract

The schema lives in `backend/src/banknoteai/ml/dataset.py`. It is a metadata and byte-integrity gate. It does not verify legal authority, the truth of a genuine/counterfeit label, sensor quality, media encoding, coverage, statistical adequacy or model performance. Those remain independent Phase 2–9 requirements.

| Manifest field | Meaning |
|---|---|
| schema_version, dataset_id, version | Immutable, versioned dataset identity |
| sources[].id / owner | Unique source and rights holder/custodian declaration |
| license_name / license_reference | Exact license or contract and a retained reference |
| commercial_use_authorized / authorization_reference | Reviewed authorization declaration and evidence pointer; a boolean alone is insufficient |
| samples[].id | Unique artifact/sample ID, not its authenticity |
| physical_note_id | Globally stable, source-namespaced physical-note identity shared across every side/channel/crop/session/derivative |
| source_id, profile_key | Source linkage and reviewed currency/denomination/design key; never infer from filename |
| side, channel | Front/back and measured acquisition channel |
| file_path, sha256 | Confined relative file path and SHA-256 of exact bytes |
| authenticity | genuine/counterfeit from adjudicated evidence, unknown during curation, or non_note for negative-input examples |
| label_reference, label_reviewer | Adjudication evidence pointer and reviewer identity; required for known labels to pass the metadata gate |
| split | train/calibration/validation/test/quarantine, fixed before augmentation |
| acquisition_id, device_id, calibration_id | Capture provenance references; their validity needs separate verification |
| derived_from | Parent sample ID for crops/augmentations; trace back to the original record |

Do not use serial number alone as physical identity: counterfeits may duplicate serials. Independent reviewers must reconcile note identities across source batches. The tool cannot detect two different photographs of the same physical note if their declared IDs are falsely different; hash checks catch identical bytes, not every visual near-duplicate.

`grouped_split(note_id, seed=...)` supplies a deterministic initial 70/10/10/10 allocation. It keeps each physical group together and is independent of file order. It does not stratify denominations/conditions or create independent site/device/family holdouts. Design those holdouts and verify sample counts before freezing the final manifest. Never reroll a seed to optimize a result on the test set.

Validation rejects repeated IDs, undeclared sources, changed/missing/out-of-root files, conflicting labels, physical-note or duplicate-byte leakage, missing/self/cyclic/cross-partition derivative lineage. Unknown labels, quarantine records, missing rights declarations or missing partitions keep the training metadata gate closed. Changing a metadata record after validation requires a new manifest version/hash and audit.

Run from the project root:

```powershell
python tools/audit_dataset.py path/to/manifest.json --dataset-root path/to/data --output .local/dataset-audit.json
```

Exit 0 means the implemented metadata checks passed; exit 1 means they did not. The report always states that commercial release is not approved by this tool. Training/evaluation commands added later must consume the checked immutable manifest and its digest, rather than silently scanning arbitrary folders.

The existing `taka-images`/test-fixture manifest intentionally lacks commercial provenance, physical-note identity and adjudicated authenticity. Keep it as a regression fixture; do not relabel or treat it as a training corpus to make this gate pass. Public candidate corpora also require rights and identity review before conversion.
