# Model training plan

No trained classifier/anomaly model is supplied. The existing template importer and benchmark are research utilities; specimen authorization and label provenance must be verified separately.

1. Obtain authorized specimens and preserve source/license, denomination/design label, physical-note ID, capture-device/calibration ID, session, condition and capture channels.
2. Partition by physical-note ID before augmentation. Keep all views, sessions, channels, derivatives and duplicate hashes of a physical note in the same partition. Hold out devices/sites/time periods for external evaluation.
3. Train denomination/design classification and a separate unknown-design rejection mechanism. Train anomaly models with an independently defined abnormality evaluation set. Never equate anomaly scores with counterfeit probability.
4. Record code/dependency version, seed, dataset manifest hash, partition manifest and model parameters. PyTorch training and MLflow tracking must be supplied/qualified in the training environment.
5. Export ONNX and compare outputs against the source model on held-out inputs. Validate preprocessing and score calibration. Runtime supports float32 NCHW RGB, resize, /255 normalization and signed-manifest mean/std.
6. Have an independent validator approve operating thresholds and report false acceptance, false rejection, unknown rejection, REVIEW/RESCAN rate, subgroup performance and CPU latency/resource consumption with confidence intervals.
7. Sign the complete manifest including artifact digest, preprocessing, labels, validation references and dataset version. Register then activate through a distinct administrator. Preserve a verified previous version for rollback.

Runtime manifest example fields: `name`, `version`, `kind` (`classifier` or `anomaly`), `artifact_sha256`, `runtime: {size: [224,224], mean: [0,0,0], std: [1,1,1], labels: [...], output_type: "logits"}`. Class labels use `INR_500_2016` style. Anomaly output must be one finite calibrated value in [0,1]. These are interface examples, not trained artifacts.

## Commercial implementation sequence

Follow phases 2–7 in [PLAN.md](PLAN.md). The machine-readable shortlist is [configs/model_candidates.json](configs/model_candidates.json). None of its entries is an installed or validated banknote weight bundle.

| Experiment | Training and selection | Independent evidence needed |
|---|---|---|
| MobileNetV3-Large baseline | Fine-tune on authorized full-note images; choose frozen preprocessing/checkpoint on development validation | Per-design confusion, acceptance coverage, unknown rejection and CPU latency |
| EfficientNetV2-S challenger | Same locked partitions; compare with baseline without tuning on the final test set | Improvement at the agreed latency/memory/false-acceptance operating point |
| Unknown recognition | Fit embedding/energy rejection and calibration on the calibration partition, including distinct withheld-design examples | Separate never-seen designs/currencies/non-notes; rejection/coverage curves |
| Sensor feature CNNs | Train channel-specific ROIs with independently adjudicated feature labels and calibration provenance | Feature-level error/abstention, cross-device performance and genuine wear |
| PatchCore baseline | Build a bounded memory bank from training-only genuine captures of the target design/channel | Held-out genuine conditions and independent abnormal/counterfeit families; measured memory and latency |
| PaDiM fallback | Compare only if PatchCore fails the resource/operating-point budget | Same independent evaluation and calibrated score contract |
| Serial OCR | PP-OCR mobile baseline for Latin, Tesseract `ben` baseline for Bengali; custom CRNN/CTC if justified by transcription data | Exact strings, character errors, abstention and per-script/per-design slices |

Use the Phase 1 manifest validator before any training job. Original images, crops, both sides, channels, sessions and augmentations of a physical note remain in one partition. Training, calibration, model-development validation and final independent evaluation are separate uses. Data selection must not leak labels through directories, capture backgrounds, source-specific filenames or device artifacts. Labels for authorized specimens come from adjudication; do not create a synthetic counterfeit corpus or label the eight existing regression images for convenience.

Record seeds, all hyperparameters, class weights, augmentation bounds, code commit, library lock, image/manifest hashes and candidate trial history. Augmentation must not destroy or invent the very feature being evaluated. MLflow tracking access must not expose raw specimen evidence or sensitive serials to unauthorized users. Model/data access requires its own permissions and retention policy.

Keep classification, anomaly, OCR and final authentication distinct. A serial format match does not verify paper/ink; an anomaly heatmap is not proof of forgery; classifier softmax is not automatically a calibrated probability. Store untransformed measurements and validated calibration/threshold metadata. Avoid treating a hand-chosen constant as confidence.

The current runtime supports one float32 NCHW image input with a classification vector or scalar anomaly output. PatchCore's feature extractor/memory-bank outputs and OCR sequence outputs require explicit new adapters and typed signed contracts; they are not drop-in compatible merely because ONNX export exists. Qualify input size/layout/color, aspect-ratio handling, normalization, output semantics, labels/alphabet, calibration and supported profile/device versions together.

Evaluate FP32 PyTorch against FP32 ONNX on held-out inputs. Only then compare CPU quantization on a representative calibration corpus and repeat every relevant decision-level safety metric. Quantization can change model behavior, so a smaller/faster graph does not automatically inherit its parent's approval. Export/sign memory banks, alphabets, calibration maps and other non-graph dependencies alongside the graph and verify each digest.

## Research and commercial-rights register

| Source checked 2026-12-11 | Verified point | Boundary |
|---|---|---|
| [Torchvision models](https://docs.pytorch.org/vision/master/models.html), [code license](https://github.com/pytorch/vision/blob/main/LICENSE) | Code is BSD-3-Clause; model documentation distinguishes weight rights | Review exact pretrained artifacts and upstream data terms separately |
| [MobileNetV3-Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html), [EfficientNetV2-S](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html) | Supported architecture candidates | Generic pretrained classifiers are not banknote authenticators |
| [PatchCore](https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html), [Anomalib license](https://github.com/open-edge-platform/anomalib/blob/main/LICENSE) | Reference-feature memory-bank approach; Apache-2.0 library code | Review backbone weights, memory-bank specimens and export/resource behavior |
| [PaddleOCR mobile language table](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html), [repository](https://github.com/PaddlePaddle/PaddleOCR), [license](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE) | Apache-2.0 code; mobile language models and VL capabilities differ; repository documents Bengali in VL | Do not promise Bengali mobile serial recognition or use generative OCR guesses as evidence |
| [Tesseract Bengali artifact](https://github.com/tesseract-ocr/tessdata_fast/blob/main/ben.traineddata), [data repository license](https://github.com/tesseract-ocr/tessdata_fast/blob/main/LICENSE) | Bengali candidate data and Apache-2.0 repository | Review exact bytes/version; test on banknote glyphs, not only general text |
| [JaalTaka dataset](https://data.mendeley.com/datasets/2m7wk5cy4c/1) | Declared CC BY 4.0; multiple specimen views | Review files, attribution, provenance, physical identities and deployment-domain mismatch; no import/validation has been performed here |
| [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) | Calibration/accuracy checks remain necessary | Benchmark on the named target CPU and preserve independent testing |

License names above describe the linked repository declarations; they are not blanket clearance of a complete commercial product or its dataset. Capture exact source versions and retained notices during the rights review. No external dataset or pretrained artifact was downloaded or automatically activated for this planning phase.

## Integrated model zoo (all architectures present in code and registry)

Ten architectures are integrated behind the existing trainers, ONNX runtimes, signed registry and maker-checker activation. Weights currently deployed are synthetic-smoke demos only (see `reports/ALL_MODELS_TRAINING_SUMMARY.json`, `reports/ANOMALY_PIPELINE_SMOKE.json`, `reports/PADIM_PIPELINE_SMOKE.json`); selecting among them for production requires authorized data and independent validation per design.

| # | Model | Kind | Trainer | Runtime | Status in live registry |
|---|---|---|---|---|---|
| 1 | MobileNetV3-Large | classifier | `ml/train_screening.py` | `vision/onnx.py` | demo1 SUPERSEDED |
| 2 | MobileNetV3-Small | classifier | `ml/train_screening.py` | `vision/onnx.py` | demo1 SUPERSEDED |
| 3 | EfficientNetV2-S | classifier | `ml/train_screening.py` | `vision/onnx.py` | demo1 SUPERSEDED |
| 4 | EfficientNet-B3 | classifier | `ml/train_screening.py` | `vision/onnx.py` | demo1 **ACTIVE** (demo) |
| 5 | ResNet18 | classifier + feature backbone | `ml/train_screening.py`, `ml/train_anomaly.py`, `ml/train_padim.py` | `vision/onnx.py`, `vision/anomaly.py` | demo1 SUPERSEDED |
| 6 | ResNet50 | classifier | `ml/train_screening.py` | `vision/onnx.py` | demo1 SUPERSEDED |
| 7 | DenseNet121 | classifier | `ml/train_screening.py` | `vision/onnx.py` | demo1 SUPERSEDED |
| 8 | ConvNeXt-Tiny | classifier | `ml/train_screening.py` | `vision/onnx.py` | demo1 SUPERSEDED |
| 9 | PatchCore (MobileNetV3-Large features) | anomaly | `ml/train_anomaly.py` | `vision/anomaly.py` PatchCoreRuntime | demo1 SUPERSEDED (rollback retained) |
| 10 | PaDiM (MobileNetV3-Large features) | anomaly | `ml/train_padim.py` | `vision/anomaly.py` PaDiMRuntime | demo1 **ACTIVE** (demo) |

Batch training: `tools/train_all_screening_models.py` (all classifier architectures, per-architecture parity + locked-test metrics in its summary). Registration of trained bundles into the signed registry: `tools/register_demo_models.py` (maker-checker, one architecture ends ACTIVE). EfficientAD, SimpleNet, DRAEM and FastFlow remain future anomaly candidates (anomalib-scale implementations) and are not yet integrated.
