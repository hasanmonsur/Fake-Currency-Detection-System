# Implementation plan and acceptance gates

BankNoteAI is a development platform, not a certified banknote authenticator.

| Phase | Deliverable | Acceptance gate | Status |
|---|---|---|---|
| 1 | Architecture, schema, requirements and threat boundaries | Documents match source and identify external dependencies | Implemented |
| 2 | Evidence engine, registry and encrypted local persistence | Missing mandatory evidence never passes; isolated API tests | Software tests pass |
| 3 | Acquisition and hardware ports | Channel, ownership and device checks; actual sensor qualification | Software contracts tested; real hardware pending |
| 4 | Model lifecycle and inference | Signature/digest verification, distinct checker, independent validation | CPU adapter and lifecycle tested; trained models pending |
| 5 | Management portal and offline sync | Login, decisions, review, approvals; failed delivery retained | Portal builds; API workflows tested; interactive browser test pending |
| 6 | Deployment and operations | Migrations, reproducible build, restore drill, security/load tests | Documentation, CI and containers supplied; production qualification pending |

Production acceptance requires authorized specimens with provenance, physical-note-disjoint evaluation partitions, approved sensor drivers, calibrated thresholds, verified mTLS ingress, penetration/load testing and institutional sign-off. These cannot be inferred from reference-template matches. No model accuracy or counterfeit detection claim is accepted without independent evaluation.

Development delivery: API/security defects fixed; integration and runtime-contract tests added; migrations supplied and round-trip verified; capture/approval/user/sync workflows exposed; Blazor portal built; deployment and operator documents supplied. Current verification is recorded in reports/development_validation.json.

User administration now includes a paginated/filterable directory, role catalogue/matrix, activation controls, password reset/change, forced password changes and immediate token revocation. All protected routes use centralized permission checks. Table views replace raw JSON in the portal. Development-only quick login uses separately provisioned test accounts and an explicit disable/deactivation command. Backend and portal component checks cover these features, including a targeted PostgreSQL administrator-demotion race.

Remaining backlog: qualified real sensor drivers and non-RGB verifiers; authorized datasets and actual training; unknown-design rejection; validated OCR; independent model validation; strict dependency inversion; PostgreSQL concurrent-writer and bootstrap-race qualification; central event materialization/replay tools; service-token rotation; outbound mTLS support; automated browser accessibility tests; dependency locking and supply-chain scan; real container builds, performance qualification and restore drill. Redis/RabbitMQ/MLflow integrations remain optional planned infrastructure.
