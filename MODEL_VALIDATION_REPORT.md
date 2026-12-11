# Model validation report

Date: 2026-12-11. Status: **not independently validated; production release blocked**.

The repository contains RGB reference templates and an inherited `reports/reference_benchmark.json`. Its provenance, specimen authorization, physical-note partition independence and threshold selection history have not been established. Results in that file are historical experimental output, not evidence of production accuracy. This development pass did not rerun that dataset or certify its labels.

No trained denomination/series or anomaly model is installed. Optional OCR is unavailable without its separately installed engine and must not be treated as validated serial recognition. Missing models and non-RGB sensor verifiers return UNAVAILABLE. A reference profile can produce experimental RGB PASS based on configured evidence; this does not constitute a certified authenticity decision.

Software tests verify decision invariants, API authorization, token rotation, encrypted storage tamper detection, maker-checker, channel gates, database migration compatibility and sync retry/idempotency. Test results are recorded in `reports/development_validation.json`. They do not measure authentication accuracy.

Required release evidence: authorized independent specimens, disjoint physical-note partitions, label review, sensor qualification, model export parity, calibrated operating thresholds, false acceptance/rejection and unknown rejection with intervals, repeatability, site/device drift analysis and independent institutional acceptance.

Commercial Phase 1 now records a researched architecture shortlist and a dataset metadata/integrity contract, leakage checks and CLI. These are development controls, not newly trained banknote models or model-accuracy evidence. JaalTaka is identified as a research candidate with a declared license; no corpus import or independent validation is claimed. Production status remains blocked on the release gates in PLAN.md.
