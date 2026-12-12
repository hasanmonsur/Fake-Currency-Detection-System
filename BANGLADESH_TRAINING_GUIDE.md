# Training AI models on Bangladeshi currency — operator guide

This guide describes the exact path from authorized BDT specimens to a deployed,
signed model in BankNoteAI. It assumes the PLAN.md gates: **no step creates or
reproduces counterfeit notes**, and no accuracy is claimed without independent
test evidence on physical-note-disjoint data.

## 0. Prerequisites (non-negotiable)

- Specimens obtained through lawful channels (Bangladesh Bank / authorized
  laboratory custody chain). Record custody documents before capturing anything.
- A registered BDT profile first (Profiles page → *Propose a profile change* →
  checker approval): real feature geometry/channels/policy signed off from
  issuer/vendor specifications. Without an approved profile key, manifests
  cannot bind to it and training outputs cannot activate.
- A capture rig whose output you can inventory: flatbed/scanner or the
  qualified multisensor device (see HARDWARE_INTEGRATION.md). Record
  `device_id` and `calibration_id` for every batch.

## 1. Capture protocol

- One physical note = one `physical_note_id`. Multiple views/sides/channels of
  the same note **must share** that id (the dataset audit rejects leakage).
- Capture variation deliberately: both sides, all profile channels, lighting,
  wear/soil states, devices/sites if multiple will be deployed.
- Counterfeit specimens only from law enforcement / authorized lab holdings,
  with independent label adjudication (who confirmed, by what reference).
- Keep source/physical-note identifiers out of model-visible filenames where
  they could leak (filenames below are renamed by the scaffold inventory only
  via the `__view` convention; store the custody mapping separately).

## 2. Organize files and scaffold the manifest

Recommended layout (folder names drive defaults):

```text
captures/
  genuine/            # or counterfeit/ , unknown/ , non_note/
    <note_id>__front_rgb.jpg
    <note_id>__back_rgb.jpg
    <note_id>__front_uv.jpg
```

`tools/scaffold_bd_dataset.py` inventories the tree, hashes every file, infers
authenticity/side/channel, assigns grouped splits, and emits a schema-valid
manifest skeleton:

```powershell
python tools/scaffold_bd_dataset.py `
  --root path/to/captures --out path/to/manifest.json `
  --dataset-id BDT-100-2023-V1 --profile-key BDT:100:2023 `
  --source-id bb-lab --owner "<custody owner>" `
  --license-name "<custody/license name>" --license-reference "<document ref>" `
  --device-id rig-01 --calibration-id cal-2026-01 `
  --acquisition-id batch-001 --group-seed bd-100-v1
```

Then, by hand and with independent review:

- set `label_reference` + `label_reviewer` on every genuine/counterfeit sample,
- set source `commercial_use_authorized` / `authorization_reference` only when
  the custody documents actually say so,
- move misclassified files (authenticity `unknown` is honest; guessing is not).

Split assignment: explicit `train/calibration/validation/test` folders win;
otherwise the deterministic grouped split (70/10/10/10 by physical note) applies.
**Never change `--group-seed` after the test partition is locked.**

## 3. Audit before training (hard gate)

```powershell
python -c "import json,sys; sys.path.insert(0,'backend/src'); from pathlib import Path; from banknoteai.ml.dataset import DatasetManifest, audit_dataset; m=DatasetManifest.model_validate_json(Path('path/to/manifest.json').read_bytes()); print(json.dumps(audit_dataset(m, Path('path/to/captures')), indent=2))"
```

Fix every `errors` entry (hash mismatches, partition leakage, conflicting
labels, derivative lineage) and every `eligibility_issues` item (each split
needs samples; trainers additionally require both classes per split for the
classifier). The trainers re-run this audit and refuse ineligible datasets.
Remember: metadata checks prove file integrity and bookkeeping — never
authenticity, rights, or performance.

## 4. Train a classifier (denomination/design + screening)

Single architecture (8 supported: `mobilenet_v3_large`, `mobilenet_v3_small`,
`efficientnet_v2_s`, `efficientnet_b3`, `resnet18`, `resnet50`, `densenet121`,
`convnext_tiny`):

```powershell
$env:PYTHONPATH="backend/src"
python -m banknoteai.ml.train_screening path/to/manifest.json path/to/captures out/bdt100-b3 `
  --profile BDT:100:2023 --architecture efficientnet_b3 --epochs 30 --batch-size 16
```

All architectures + per-architecture metrics summary:

```powershell
python tools/train_all_screening_models.py --manifest path/to/manifest.json \
  --root path/to/captures --output-root out/bdt100-all --profile BDT:100:2023 --epochs 30
```

Each run freezes checkpoint selection on validation, temperature-calibrates on
the calibration partition, exports ONNX, verifies torch↔ONNX parity, and only
then touches the locked test partition once. Read `report.json` — including the
counterfeit screened-genuine count and its one-sided 95% bound
(`1 - 0.05^(1/n)`; claiming ≤0.1% false-accept needs ≥2,995 independent
counterfeit notes with zero false accepts).

### Denomination classifier (CC0 Bangla-Money dataset)

`tools/train_bdt_denomination.py` trains a MobileNetV3-Small denomination
classifier (9 classes: 1, 2, 5, 10, 20, 50, 100, 500, 1000) on the CC0-1.0
[Bangla-Money-Dataset](https://github.com/nsojib/Bangla-Money-Dataset)
(1,646 Training + 333 Testing phone photos; clone to `.local/bangla-money`):

```powershell
.local/ml-venv/Scripts/python tools/train_bdt_denomination.py `
  --dataset-root .local/bangla-money --output .local/bdt-denom-out --epochs 6
```

The export manifest carries `runtime.task = "denomination"` with bare
denomination labels; the vision pipeline compares the prediction against the
verified profile's denomination (PASS on confident match, FAIL on confident
mismatch, INCONCLUSIVE otherwise). This detects **denomination only** — it is
not an authenticity judgement. Register it bound to any live BDT profile
(e.g. `BDT:100:2023`) via §6; held-out accuracy is reported in `report.json`
against the dataset's own Testing split (same-physical-note leakage across
that split is possible, so treat it as an engineering benchmark). Note the
system Python cannot export ONNX (protobuf gencode/runtime mismatch) — always
train with `.local/ml-venv`.

### Authenticity (genuine/counterfeit) classifier — JaalTaka

`tools/train_bdt_authenticity.py` trains a MobileNetV3-Small binary
genuine/counterfeit classifier on **JaalTaka** (Data in Brief 2025, CC BY 4.0,
DOI `10.17632/2m7wk5cy4c.2`): 1,390 note folders (802 genuine from Sonali,
Agrani and Rupali banks; 588 counterfeit supplied by RAB), six smartphone
security-feature views per note, 500 and 1000 BDT only.

```powershell
.local/ml-venv/Scripts/python tools/train_bdt_authenticity.py `
  --dataset-root C:/Users/hasan/jaaltaka/JaalTaka --output .local/bdt-auth-out --epochs 8
```

The dataset augmented 649 physical notes into 1,390 note folders, so the tool
splits by note folder **and** audits cross-split near-duplicates with a small
perceptual fingerprint; `report.json` records both raw and de-duplicated
held-out accuracy, a per-note (mean-over-views) confusion matrix, a threshold
sweep, and the chosen screening thresholds. Never quote the raw number as a
field accuracy.

Deployment is **multi-view**: the export manifest carries
`runtime.task = "authenticity"` and `labels = ["genuine","counterfeit"]`. The
vision pipeline scores each supplied view and aggregates the mean/max
counterfeit probability (`authenticity.multiview` evidence, PASS / FAIL /
INCONCLUSIVE). Only `POST /api/v1/decisions/analyze-multiview` (1–6 images)
runs it; the single-image `/analyze` path deliberately leaves it UNAVAILABLE
because a whole-note photo is not interchangeable with the close-up views the
model was trained on. Register the artifact with `kind = "authenticity"` and
bind it to a live BDT profile (`BDT:500:2023`); the model covers both 500 and
1000 taka because those are the dataset's denominations.

Honest limits: 500/1000 BDT only, counterfeit samples from a single source,
augmentation-built fakes, geographically limited genuine sample. This is a
research screening signal; the decision engine still never auto-PASSes and the
commercial gate remains closed.

#### Measured results (JaalTaka run, Dec 2026)

Trained MobileNetV3-Small (ImageNet-pretrained), early-stopped after epoch 4
(best validation note accuracy 0.9904). Held-out, note-level (mean over six
views, threshold 0.5): **raw 208/210 = 0.9905**; after excluding the 46
held-out notes flagged as near-duplicates of training notes,
**164/164 = 1.0000** (108 genuine + 56 counterfeit). Per-view accuracy
0.9738 (1,260 views). Both raw errors were themselves flagged duplicates
(genuine `note_406` scored 0.825 counterfeit; counterfeit `note_405` scored
0.074). Under ±15% exposure shift, held-out accuracy was unchanged (0.9905).
The similarity histogram is bimodal (114 notes ≤0.90; a cluster ≥0.97), so
the 0.99 dedup threshold is conservative — some 0.97–0.99 augmented copies
remain in the "dedup" set, which is why both numbers are always reported.

Validation-derived thresholds were 0.50/0.50 (recall and specificity ≥0.95
targets met). The deployed profile is deliberately stricter (FAIL at mean
counterfeit ≥0.80; PASS at mean ≤0.20 and max view ≤0.40): on held-out notes
that operating point decides 200/210 (the same 2 errors) and abstains on 8.
Live-API verification on 8 held-out notes (6 views each) was 8/8 decided
correctly — counterfeits escalated to SUSPECT, genuine notes to REVIEW
(denomination evidence abstains on segment views, correctly fail-closed).
Full trainer output: `reports/BDT_AUTHENTICITY_JAALTAKA.json`;
API check: `reports/BDT_AUTHENTICITY_API_VERIFY.json`.

External whole-note diagnostic (`reports/BCCID_EXTERNAL.json`, second
dataset applied as single whole-note images at threshold 0.5): overall
accuracy 0.858 (1,286 images), genuine specificity 0.872 (1,046/1,199),
counterfeit recall 0.667 (58/87 files; 16/27 originals, 42/60 augmented
copies). Read this as a *framing* result, not a model-quality reversal:
the model was trained on security-feature segment views, and whole-note
photos are out-of-distribution for it (12.8% of genuine whole notes score
counterfeit). Deployment must therefore use the multi-view segment path;
never reuse segmentation-trained weights on whole-note photos.

#### Why JaalTaka and not a ready-made model? (web survey, Dec 2026)

No downloadable pretrained genuine/counterfeit weights for Bangladeshi taka
were found anywhere: GitHub/Hugging Face/Roboflow hits are Indian, Nepali,
Malaysian or Philippine note models (wrong currency — applying one to taka
would be invalid), denomination-only detectors (e.g. a YOLOv8 BDT recogniser;
BankNote-Net is a currency/denomination encoder for assistive recognition,
not authenticity), or papers without released weights. JaalTaka is the only
public BDT dataset with RAB-sourced counterfeits. The authors' best reported
architecture is DenseNet121 (0.989 accuracy, Data in Brief Table 6), but under
a random split that leaks augmented copies of the same physical note across
train/test, so that ranking is not trustworthy evidence for deployment; we
therefore train a small local MobileNetV3 and report leakage-audited,
de-duplicated metrics. A second, independently published dataset —
*Bangladeshi Counterfeit Currency Image Dataset*
(`10.17632/gzzz5nrvbn.1`, CC BY 4.0; 1,286 images: 1,199 genuine, only 87
counterfeit) — is used as an **external diagnostic**, not training data,
via `tools/eval_bdt_external.py`. Its tiny counterfeit count and whole-image
framing mean its numbers corroborate or challenge robustness; they are not
comparable to the held-out per-view metrics.

## 5. Train anomaly models (genuine-only)

```powershell
python -m banknoteai.ml.train_anomaly path/to/manifest.json path/to/captures out/bdt100-patchcore `
  --profile BDT:100:2023 --architecture mobilenet_v3_large --coreset-size 4000
python -m banknoteai.ml.train_padim path/to/manifest.json path/to/captures out/bdt100-padim `
  --profile BDT:100:2023 --architecture resnet18 --feature-dim 128
```

PatchCore/PaDiM learn from genuine captures only; counterfeit samples are
scored for the report. Anomalous ≠ counterfeit: worn genuine notes must be in
validation so the operating point separates wear from suspicious evidence.

## 6. Register, approve, activate

1. Generate a signing keypair **outside the repo** and pin the public key on
   the API (`BNAI_PINNED_MODEL_PUBLIC_KEYS`); never commit private keys.
2. Sign the canonical manifest (includes `artifact_sha256`, `profile_key`,
   runtime config, expiry). The portal Models page (*Register a signed model
   bundle*) or `tools/register_demo_models.py --profile-key BDT:100:2023`
   submits it; registration re-verifies signature, digest, lifecycle and
   profile binding. For an authenticity bundle use the dedicated
   `tools/register_bdt_authenticity.py`, which copies the *measured* metrics
   and dataset provenance out of `report.json` into the signed manifest and
   refuses to register when no measurement exists:
   `tools/register_bdt_authenticity.py --bundle .local/bdt-auth-out --version jaaltaka-v2 --profile-key BDT:500:2023 --approve`.
3. A **different** administrator approves activation (Approvals page or the
   model's *Approve & activate* button). Maker-checker is enforced server-side.
4. Verify in Analyze: classifier/anomaly evidence rows appear with the new
   model's outputs; decisions remain evidence-gated (missing mandatory
   channels still block PASS). Authenticity evidence appears only through the
   *Counterfeit authenticity check (multi-view)* panel (1–6 security-feature
   views); the single-image Analyze form reports it UNAVAILABLE by design.

## 7. Operate: suspend, rollback, revalidate

- **Suspend** (Models page, immediate, audited): stops a deployed model of
  that kind instantly — evidence falls back to UNAVAILABLE, decision engine
  escalates instead of passing notes. Use first in any incident.
- **Propose activation** (Models page): queues checker approval to restore a
  suspended/superseded bundle after investigation (signature, digest, expiry
  and profile binding are re-verified at proposal and again at activation).
- **Rollback** (Models page): restores the previously active model of a kind.
- New counterfeit families, new designs, or drift metrics ⇒ revalidate on a
  fresh independent set; never retrain-and-autoactivate.

## Common failure modes

| Symptom | Likely cause |
|---|---|
| `dataset is not eligible` | audit errors (leakage, missing labels, empty split) — fix data, not code |
| Classifier always INCONCLUSIVE | expected label missing from model outputs, or confidence below profile threshold — check label set vs profile |
| Anomaly scores all ≈ same | too few genuine training notes for the feature dimension (Gaussians/coreset underdetermined) — collect more genuine notes or reduce feature dim |
| Parity check fails | preprocessing mismatch between trainer and runtime — keep letterbox + normalization identical to manifest |
| Activation rejected | signature/digest/expiry/profile binding failure — re-sign the exact canonical manifest bytes |

## OCR setup (Bangla + English)

The Learn page OCR (`POST /api/v1/ocr/read`, `vision/ocr.py`) merges two offline engines:

- **RapidOCR** (bundled PP-OCR models) — Latin/digits primary engine; reads taka serials well even on small images. When vendored ONNX files exist under `backend/data/ocr-models/ppocrv5/` (PP-OCRv5 detector + English recognizer converted to ONNX, Apache-2.0 via monkt/paddleocr-onnx), the engine upgrades to them automatically — in fixture A/B tests the v5 detector reads small denomination numerals (500/100/1000) that the bundled v4 detector misses. PP-OCRv5 has no Bengali recognizer, so Bengali script still comes from EasyOCR below.
- **EasyOCR (`bn`+`en`, optional)** — adds Bengali-script lines RapidOCR cannot read. Install with `pip install easyocr` (plus `scikit-image`); models download once into `~/.EasyOCR` on first use, so pre-download them during image build for offline deployments. Lines merge only when they contain Bengali script (confidence ≥ 0.30, replacing overlapping Latin misreads) or high-confidence English (≥ 0.70, non-overlapping), so degraded images are not polluted.

Bengali *digits* (০-৯) are normalized to ASCII for serial candidates in both engines. Accuracy on real notes must be validated on qualified high-resolution scans (Phase 3): the bundled 236×145 web fixtures are below readable resolution for Bengali glyphs, which is why the demo sample yields Latin/digit lines only. A Tesseract `ben+eng` adapter remains a documented alternative where the system binary and traineddata are provisioned.
