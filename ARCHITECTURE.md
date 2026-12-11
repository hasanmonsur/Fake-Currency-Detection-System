# Architecture

FastAPI exposes versioned routes. Domain objects and the deterministic DecisionEngine implement six outcomes. Application services orchestrate acquisition, verification, review, approval, audit and an outbox. SQLAlchemy repositories persist transactions in SQLite for development or PostgreSQL for deployment. Evidence is encrypted with AES-GCM in a content-addressed filesystem store. Currency profiles define required channels and mandatory features; unknown and disabled profiles cannot authenticate.

OpenCV modules preprocess RGB images and produce observed template, bleed-line and serial evidence. Undeployed classifiers and anomaly detectors report UNAVAILABLE. RGB similarity does not establish UV, infrared, transmitted-light or magnetic verification. Hardware adapters must supply measured frames; simulation is test-only. Blazor server components call the API with per-session bearer credentials.

The trust boundary includes the API, database, signing keys and evidence keys. A TLS gateway is responsible for real client certificate verification; caller-supplied certificate headers alone are not authentication. The outbox requires receiver idempotency and acknowledgement before publication. The platform never posts CBS financial transactions.

Application services currently import persistence models; stricter dependency inversion remains a refactoring item. Redis, RabbitMQ, MLflow and PyTorch training are optional planned integrations, not active runtime guarantees.
