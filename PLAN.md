# BankNoteAI commercial development plan

Version 2.0 · 2026-12-11 · Owner: product/engineering · Initial market assumption: Bangladesh.

Build a commercial, evidence-based currency screening and authentication platform for staffed banking and cash-handling counters. Start with explicitly approved BDT 100/500/1000 design series, then qualify additional currencies independently. This is a proposed scope, not a statement that any particular design is currently supported or legal tender.

The existing application is a development foundation. A passing software suite, a denomination classifier or a familiar-looking image is insufficient for commercial authentication. Production release depends on measured sensor evidence, authorized specimens, independently validated operating thresholds and the customer's formal acceptance.

## 1. Current baseline and completion rules

| Area | Existing evidence | Remaining commercial work |
|---|---|---|
| FastAPI, PostgreSQL, Blazor | Running locally; migrations; table views | Installation/upgrade support, HA/DR, qualified deployment |
| Accounts and RBAC | Five roles, forced password changes, revocation, admin safeguards | SSO/MFA, service identity, account lifecycle and enterprise policy qualification |
| Decision engine | Six outcomes; missing mandatory evidence blocks PASS | Approved profiles, confidence calibration and production release controls |
| Image processing | RGB quality checks and experimental INR reference checks | Single-note localization, both sides, measured multisensor verifiers |
| Models | CPU ONNX adapter; signed registration/approval/rollback scaffolding | Actual trained/validated banknote models; enforce validation-based activation |
| Evidence and audit | AES-GCM storage, digest checks, audit chain | Key rotation, immutable checkpoints, retention, resource and concurrency qualification |
| Offline sync | Durable outbox, retries, idempotent receiver | Central event materialization, reconciliation, replay, outbound mTLS/token rotation |
| Verification baseline | 85 backend tests and 9 portal checks recorded before this phase | ML, hardware, interactive browser, performance and independent acceptance evidence |
| Local taka images | Eight unmodified fixtures; 28 image-handling tests | No authenticity labels, provenance approval or production training eligibility |

Status meanings: **implemented** means the named engineering deliverable exists and its tests pass; **validated** requires its stated validation evidence; **released** requires the full commercial gate. These terms are not interchangeable. No future phase is marked complete solely because its scaffolding exists.

Phase 1 below covers planning, model selection and dataset-governance tooling. Later phases stay open until their own acceptance criteria are met. Execute independent software tasks while waiting for data/hardware, but do not promote dependent production behavior across a failed gate.

## 2. Product boundary and architecture

Offer two explicitly separated modes:

| Mode | Input | Allowed assurance |
|---|---|---|
| Image screening | Uploaded/mobile RGB photographs | Denomination/design suggestions, quality feedback and escalation; no commercial authenticity PASS by default |
| Qualified counter authentication | Approved device, calibrated required channels, approved design/profile/model release | Six-outcome evidence decision within the validated device/design/condition envelope |

Separate note fitness (wear, tears, stains) from authenticity. Unknown designs, ambiguous identity and missing sensors must not be converted into counterfeit labels. A serial repeat is an investigation signal, not proof of counterfeit. The application never posts CBS transactions or autonomously takes legal action.

Target pipeline: device identity/calibration → single-note/side/quality checks → rectification → denomination/design recognition and unknown rejection → required-channel acquisition → independent feature measurements → anomaly/OCR evidence → deterministic decision policy → encrypted evidence, audit and outbox → supervisor review → central monitoring.

Maintain the existing Python/FastAPI/ONNX/PostgreSQL/Blazor stack. Train with PyTorch in a separate reproducible environment. Use MLflow for approved experiment tracking and model lineage. Add RabbitMQ for central asynchronous processing only when the central worker is implemented; use Redis for shared rate limits/cache/leases where required. Keep local inference and durable decisions available without those central services. Use encrypted object storage with immutable retention for central evidence. Start with isolated per-customer deployments; shared multi-tenancy requires a separate tenant-isolation gate.

## 3. Suitable AI candidates

Candidates are engineering selections, not deployed banknote models. Architecture code, pretrained weights, training data and redistribution rights need separate review. Pin exact versions and artifact hashes after that review; do not automatically track `latest`.

| Task | First candidate | Challenger/fallback | Qualification requirement |
|---|---|---|---|
| Note localization, side, geometry | OpenCV contour/geometry baseline in controlled tray | Small trained segmentation/keypoint model if baseline fails | Reject collages, multiple notes, partial notes and screen/replay inputs; preserve aspect ratio |
| Currency/denomination/design | Fine-tuned MobileNetV3-Large, full-note RGB inputs | EfficientNetV2-S for quality/latency comparison | Physical-note-disjoint evaluation, per-design metrics, unknown rejection, CPU ONNX parity |
| Unknown-design rejection | Calibrated embedding-distance/prototype rejection plus confidence/quality gates | Energy-based score evaluated on held-out designs | Never force every image into a known class; calibrate on distinct data |
| RGB/UV/IR/transmitted feature verification | Per-feature measurements plus compact CNNs for authorized sensor-specific ROIs | ResNet-18 reference backbone | Only the measured channel can satisfy its feature; no RGB proxy for unavailable physical evidence |
| Unseen abnormality | PatchCore with bounded memory bank, trained on approved genuine captures | PaDiM if memory/latency is unsuitable | Anomaly is supporting evidence; wear and new genuine designs must be represented in validation |
| Latin serial OCR | PP-OCR mobile recognizer on validated serial crops | Custom lightweight CRNN/CTC | Exact-string accuracy, abstention, digit/letter confusions and independent crops |
| Bengali serial OCR | Tesseract `ben` baseline, then custom CRNN/CTC with an audited alphabet | PaddleOCR-VL Bengali candidate for offline investigation only | Do not assume PP-OCRv5 mobile Bengali support; no generative reconstruction of unreadable serials |
| Final authentication | Deterministic evidence gates and approved thresholds | Calibrated score fusion only after validation | No LLM/VLM verdict, no unexplained binary classifier as sole proof |

Torchvision documents MobileNetV3-Large and EfficientNetV2-S and warns that pretrained weights may have separate terms. PatchCore uses a reference feature memory bank; its memory/CPU cost needs measurement. PP-OCRv5 mobile language coverage differs from PaddleOCR-VL, whose repository documents Bengali support. References and license boundaries are in [MODEL_TRAINING_PLAN.md](MODEL_TRAINING_PLAN.md).

## 4. Phased delivery roadmap

Effort estimates are planning ranges for a small dedicated team with usable inputs. They exclude procurement, specimen authorization, independent laboratory scheduling and customer approval. Do not promise an elapsed completion date until those dependencies are available.

| Phase | Deliverable | Depends on | Indicative effort | Exit gate | State |
|---|---|---|---|---|---|
| 0 | Existing engineering baseline | — | Already delivered | Recorded software tests/builds and known gaps | Complete as development baseline |
| 1 | Commercial scope, model shortlist, data contract and leakage/provenance validator | 0 | 1–2 engineering weeks | Plan, catalogue, data validator and its tests; explicit external dependency register | Engineering deliverables complete; 18 new tests pass |
| 2 | Authorized BDT corpus and signed-off feature/profile specification | 1 | 3–6 data/engineering weeks plus acquisition | Rights/labels independently checked; physical-note-disjoint partitions; supported designs fixed | Open; external specimens/authority required |
| 3 | Controlled capture and qualified hardware adapters | 1; specimen access from 2 | 3–5 engineering weeks plus hardware | Single-note, correct side, calibration, fault/replay/partial-capture tests; repeatability report | Open |
| 4 | Denomination/design model and unknown rejection | 2, 3 | 3–5 ML weeks | Frozen independent test results; accepted recognition/rejection coverage; export parity | Open |
| 5 | Measured security features and anomaly model | 2–4 | 4–7 ML/hardware weeks | All mandatory sensor verifiers validated; unseen-family/wear evaluation | Open |
| 6 | Serial OCR and cross-view consistency | 2–4 | 2–4 ML weeks | Exact serial accuracy and abstention by script/design; no identity invention | Open |
| 7 | Production decision policy and controlled model release | 4–6 | 2–3 engineering weeks | Signed validation manifest, independent approval, all hard gates and rollback tested | Open |
| 8 | Commercial operations and central platform | 1; integrates 3–7 | 4–6 engineering weeks | Branch/device policies, SSO/MFA, reconciliation, immutable audit, tenant isolation and support workflows | Open |
| 9 | Security, performance and independent validation | 3–8 | 3–5 validation weeks | Frozen acceptance suite, load/security/DR/hardware reports, no unresolved release blockers | Open |
| 10 | Shadow pilot, limited rollout and commercial release | 9 | 4–6 pilot weeks | Approved evidence, stable supervised pilot, support/SLA readiness and release authorization | Open |

### Phase 1 — commercial and data foundations

- Replace the preliminary plan with this version; maintain the baseline record and a task/dependency register.
- Specify commercial modes, release evidence and model candidates with primary-source/license references.
- Add a versioned dataset manifest: globally stable physical-note/sample IDs, source/rights references, known or quarantined labels, design, side/channel, acquisition/device/calibration, bytes checksum, partition and derivative lineage.
- Implement deterministic physical-note grouping and a validator for file integrity, path confinement, group/hash/derivative leakage, conflicting labels, unknown training labels and missing rights declarations.
- Treat its result as **metadata checks**, never legal clearance, verified authenticity or achieved model quality. Leave sample-count adequacy and independent provenance/label review as explicit gates.
- Exit: tested tooling and documentation; no fabricated BDT profile, dataset or trained accuracy.

Completion evidence: [reports/commercial_phase1.json](reports/commercial_phase1.json), exported [JSON schema](backend/schemas/dataset-manifest-v1.schema.json), 18 dataset-governance tests and 103 total backend tests with PostgreSQL integration enabled. This completes the Phase 1 engineering gate, not the later specimen/rights, hardware, independent model-validation or commercial-release gates.

### Phase 2 — authorized data and currency registry

- Agree source custody/rights with the bank/issuer or authorized laboratory. Obtain genuine and lawfully held counterfeit specimens through those parties. Do not acquire or reproduce counterfeit notes to create a dataset.
- Define versioned BDT design identities from issuer documentation and qualified specimen review; include concurrent designs, commemorative/withdrawn/unknown treatment, both sides and every required channel. Do not derive issue dates or support status from filenames.
- Document feature IDs, valid sensor modality, measurable tolerances, calibration and failure/abstention policy in access-controlled specifications. Public feature guidance is context, not a machine-authentication certification.
- Capture condition/device/site/session variation; obtain independent label adjudication. Keep source/physical-note identifiers out of model-visible filenames and backgrounds.
- Freeze train, calibration, development-validation and independent-test partitions before augmentation. Hold out sites/devices/time periods and counterfeit families where available; report any missing strata.
- Investigate [JaalTaka](https://data.mendeley.com/datasets/2m7wk5cy4c/1) as a research candidate: the page declares CC BY 4.0 and multiple views. Verify actual contents, attribution, physical-note grouping, label provenance, authority and fit to our capture equipment before import. Its image count is not an independent physical-note sample count.
- Exit: reviewed rights records, immutable manifests, no leakage, enough independent validation material for the claims being proposed, and signed-off scope. The eight existing taka fixtures alone do not meet this gate.

### Phase 3 — acquisition and hardware

- Select one counter device class; obtain actual SDK/protocol, illumination characteristics, safety guidance and calibration procedure. No hardware purchase is assumed authorized by this plan.
- Bind RGB front/back, UV, IR, transmitted and magnetic measurements to a single note/session with timestamps, device identity, calibration and replay protection.
- Add transport-specific binary sensor schemas; never force magnetic measurements through an image endpoint.
- Replace whole-frame blind resizing with localized single-note geometry. Add side/orientation checks and reject collages, overlaps, partial captures and unsupported capture conditions.
- Test channel substitution, repeated frames, expired calibration, unplug/reconnect, timeout, transport failure and offline recovery. Qualify sensor optical/electrical safety with the responsible hardware party.
- Exit: measured repeatability and device qualification; mandatory unavailable channels still block authentication.

### Phase 4 — recognition and unknown rejection

- Train MobileNetV3-Large baseline and EfficientNetV2-S challenger on approved data with frozen preprocessing and reproducible seeds.
- Classify currency/denomination/design/side, not authenticity. Compare embedding-based unknown rejection against calibrated confidence baselines on withheld genuine designs and non-note inputs.
- Measure per-design confusion, unknown false acceptance, coverage and quality/condition/device slices. Treat operator selection as an input hint, not proof of design.
- Export FP32 ONNX; record PyTorch/ONNX parity and CPU latency/memory. Quantize only after representative calibration and a repeated accuracy/safety evaluation.
- Exit: independent recognition/rejection evidence and a reproducible signed candidate bundle; no production activation yet.

### Phase 5 — security features and anomaly screening

- Build one verifier per approved feature/channel with an evidence record that names the input digest, ROI, calibration, model/threshold version and abstention reason.
- Compare feature-level CNNs to interpretable measurement baselines; do not discard the baseline unless the challenger earns its operating point on independent data.
- Train PatchCore per supported design/channel on genuine capture distributions; cap memory-bank size and measure CPU behavior. Keep memory-bank identifiers out of test partitions. Compare PaDiM when needed.
- Calibrate raw anomaly distances; neither a min/max transform nor a high score establishes counterfeit probability. Use condition strata to separate legitimate wear from suspicious evidence.
- Exit: sensor-specific validation, held-out counterfeit-family analysis, confidence/abstention behavior and resource budgets.

### Phase 6 — OCR

- Detect/crop serial panels at adequate resolution, determine script, normalize equivalent digit encodings and compare independently read panels where the design provides them.
- Establish Tesseract Bengali and PP-OCR Latin baselines; fine-tune a compact CRNN/CTC only after rights-reviewed transcriptions exist.
- Report whole-string accuracy, character error rate and unreadable/abstained rate separately. Do not invent checksums that the issuing authority does not specify.
- Restrict serial visibility, retention and duplicate search; a matching format or repeated serial alone cannot produce PASS/SUSPECT.
- Exit: validated OCR on relevant scripts, fonts, conditions and devices. Keep OCR optional if its mandatory-use gate is not met.

### Phase 7 — decision and release controls

- Preserve six outcomes and mandatory-evidence precedence. Missing confidence, wrong channel, out-of-scope design, bad geometry/quality, stale calibration or undeployed model cannot become PASS.
- Explicitly separate experimental/image-screening and qualified-authentication outputs in persisted/API/UI records. Reference-template/experimental profiles cannot be silently activated for production.
- Require signed manifests binding model bytes, preprocessing, dataset/partition hashes, feature/profile/policy/device compatibility, validated thresholds, metrics/intervals, expiry and independent approver.
- Enforce those requirements during activation and runtime loading, not merely in documentation or a user-editable `approved=true` field.
- Fix runtime gaps before deployment: typed tensor contracts, calibration parameters, channel-specific routing, removal of arbitrary confidence constants, safe model-session caching and version-attributable decisions.
- Exit: reproducible replay of decisions; stale/incompatible/revoked packages fail closed; maker cannot approve their release; rollback restores a known validated compatible bundle.

### Phase 8 — enterprise platform and commercial operation

- Add organizational branch/device ownership and policy scope. Before shared hosting, prove database/API/object/audit isolation across tenants, including support and service accounts.
- Integrate customer SSO/OIDC and MFA for privileged users, managed service credentials, password/rate-limit/lockout policy and audited emergency access.
- Complete central event materialization/reconciliation, receiver concurrency, dead-letter inspection/replay, outbound mTLS and credential rotation. Keep financial posting outside the system.
- Provide table-based review queues, evidence permissions, approved exports, bilingual operator guidance, device fleet health, dataset/model governance and customer support diagnostics.
- Add immutable external audit checkpoints, encryption-key rotation, retention/deletion rules, storage quotas and recovery operations.
- Produce install/upgrade/uninstall/runbooks, license notices/SBOM, signed installers/images, customer entitlements, support ownership, incident escalation and unit economics.
- Exit: functional and security acceptance for enterprise operations; all test accounts/quick login disabled in release deployments.

### Phase 9 — independent verification

- Freeze code/model/policy/device/firmware versions and an untouched physical-note-disjoint test set. Validation staff must be independent of threshold tuning.
- Execute hardware, model, end-to-end decision, RBAC/tenant, adversarial input/resource, mTLS, dependency/supply-chain, performance/soak and backup/restore tests.
- Prove real installation and image/container execution, not just manifests/build scripts. Exercise offline outage, central duplicates, disk exhaustion, key/model rotation and rollback.
- Report denominator definitions and confidence intervals; REVIEW/RESCAN/UNSUPPORTED are not counted as successful counterfeit classification. Prevent reject-everything systems from appearing safe by reporting genuine PASS coverage alongside false acceptance.
- Exit: all agreed targets and legal/customer acceptance obligations met; unresolved high-impact security or false-acceptance issues block release.

### Phase 10 — supervised pilot and launch

- Start in shadow mode against the bank's approved process. Preserve human decisions and discrepancies; no autonomous financial action.
- Run a bounded supervised pilot across agreed sites/devices/conditions with daily operational and drift review. A new counterfeit alert triggers controlled revalidation, not automatic retraining/release.
- Confirm monitoring, escalation, staff training, rollback, restore, support/SLA, billing/entitlements and customer sign-off.
- Release an exact supported-currency/design/device matrix and a dated model-validation report. Expand one qualified design/device/currency at a time.
- Exit: formal commercial release record; continue periodic revalidation and retirement of unsupported releases.

## 5. Proposed acceptance targets

These are initial engineering targets for stakeholder review, not measured results, legal standards or guarantees. Tightening/relaxing them must be recorded before the independent test set is examined.

| Measure | Initial target | Measurement rule |
|---|---|---|
| Missing mandatory evidence | Zero PASS | Exhaustive policy/property/fault tests plus end-to-end missing-channel cases |
| Supported-design recognition | ≥99.5% at a declared coverage | Per-design and macro metrics on independent physical notes; report abstentions |
| Counterfeit false acceptance | One-sided 95% upper bound ≤0.1% | Counterfeit physical notes incorrectly receiving commercial PASS; independent note-level trials |
| Genuine usability | ≥95% first-attempt PASS for in-scope qualified captures | Report REVIEW/RESCAN/SUSPECT by condition; never suppress difficult valid captures |
| Unknown/out-of-scope inputs | No unsupported design promoted to qualified PASS; report confidence bound | Withheld designs/currencies, non-notes, collages and capture violations |
| OCR | ≥99% exact serial read among accepted reads, with separately reported coverage | Per script/design/device; abstention allowed and measured |
| Local decision latency | Proposed warm p95 ≤2 s, p99 ≤3 s after required capture completion | Fixed, named CPU/RAM/OS/device/image dimensions; report cold start and throughput separately |
| Edge memory | Proposed ≤2 GiB process working set on an 8 GiB reference device | Sustained full pipeline, including anomaly bank and concurrent workloads |
| Durability and recovery | No acknowledged decision loss in fault tests; proposed central RPO ≤15 min/RTO ≤4 h | Prove with restore/outage drills; backups cover DB, objects and keys coherently |
| Central service availability | Proposed 99.9% monthly target, with agreed exclusions | Measured externally; local offline behavior has its own acceptance tests |

For zero observed false accepts in `n` independent counterfeit trials, the one-sided 95% binomial upper bound is `1 - 0.05^(1/n)`. Reaching ≤0.1% requires at least 2,995 such trials with zero false accepts. Correlated views/augmentations of one note do not increase that independent count. Per-design/condition claims may require substantially more and stratified samples. This is a sample-size illustration, not evidence that the system meets the target.

## 6. Resources, dependencies and release ownership

Suggested delivery roles: technical lead/backend, ML/CV engineer, data steward/annotator with independent label review, hardware engineer/vendor, frontend/product engineer, QA/security/operations, and an independent bank/laboratory validation owner. Several roles may be part-time; independence at release approval still matters.

External dependencies: specimen/feature rights and custody, qualified hardware/SDK/calibration, sufficient genuine/counterfeit/OOD coverage, training compute, independent validation access, applicable local obligations and a customer pilot sponsor. None is assumed already obtained. No purchase, external message or public release is authorized merely by this plan.

Track scope/date changes in this file and detailed work in [COMMERCIAL_BACKLOG.json](COMMERCIAL_BACKLOG.json). Each task records implementation status separately from evidence/approval. At every gate, attach the test command, result, artifact hash and remaining limitations. Keep `MODEL_VALIDATION_REPORT.md` factual; never replace missing measurements with targets or old benchmark numbers.

## 7. Source register

Primary references checked 2026-12-11. They inform candidate selection and process; they do not certify this product.

- [Bangladesh Bank genuine-note identification guidance](https://www.bb.org.bd/en/index.php/currency/fakenoteidentification) — current issuer reference entry point; obtain design-specific authoritative material during Phase 2.
- [Torchvision MobileNetV3-Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html), [EfficientNetV2-S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html), [weights/license notice](https://docs.pytorch.org/vision/master/models.html), [code license](https://github.com/pytorch/vision/blob/main/LICENSE).
- [Anomalib PatchCore](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html), [Anomalib license](https://github.com/open-edge-platform/anomalib/blob/main/LICENSE).
- [PP-OCRv5 language/model table](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html), [PaddleOCR-VL Bengali release note](https://github.com/PaddlePaddle/PaddleOCR), [PaddleOCR license](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE), [Tesseract Bengali data](https://github.com/tesseract-ocr/tessdata_fast/blob/main/ben.traineddata), [tessdata license](https://github.com/tesseract-ocr/tessdata_fast/blob/main/LICENSE).
- [JaalTaka dataset and declared license](https://data.mendeley.com/datasets/2m7wk5cy4c/1) — research candidate requiring content/provenance review.
- [ONNX Runtime quantization guidance](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) — calibration and quality checks required after quantization.
- [NIST SSDF SP 800-218](https://csrc.nist.gov/pubs/sp/800/218/final) — secure-development process reference; adoption is not certification.
