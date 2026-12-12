"""Typed, environment-driven configuration.

All secrets come from the environment (or a mounted secret file); nothing is
hard-coded and the process refuses to start in production with development
defaults.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BNAI_",
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "dev"
    app_name: str = "BankNoteAI"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    # --- persistence -------------------------------------------------
    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'banknoteai.db').as_posix()}"
    redis_url: str | None = None
    rabbitmq_url: str | None = None
    mlflow_tracking_uri: str | None = None

    # --- paths -------------------------------------------------------
    registry_dir: Path = Path(__file__).resolve().parent / "registry" / "profiles"
    templates_dir: Path = BACKEND_ROOT / "data" / "templates"
    evidence_dir: Path = BACKEND_ROOT / "data" / "evidence"
    models_dir: Path = BACKEND_ROOT / "data" / "models"
    reports_dir: Path = BACKEND_ROOT / "data" / "reports"
    dataset_export_dir: Path | None = None

    # --- security ----------------------------------------------------
    jwt_secret: str = "dev-only-change-me-at-least-32-bytes"
    jwt_issuer: str = "banknoteai"
    jwt_audience: str = "banknoteai-portal"
    access_token_ttl_seconds: int = 900
    refresh_token_ttl_seconds: int = 28800
    jwt_algorithm: str = "HS256"
    jwt_private_key_path: Path | None = None
    jwt_public_key_path: Path | None = None
    evidence_encryption_key: str = "dev-only-evidence-key-change-me"
    device_enrolment_token: str = "dev-only-enrolment-token"
    require_mtls: bool = False
    tls_certfile: Path | None = None
    tls_keyfile: Path | None = None
    tls_ca_certs: Path | None = None
    bootstrap_token: str | None = None
    mtls_client_cert_header: str = "X-Forwarded-Client-Cert"
    pinned_model_public_keys: list[str] = Field(default_factory=list)
    cors_origins: list[str] = Field(default_factory=list)
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "testserver"]
    )

    # --- behaviour ---------------------------------------------------
    max_upload_bytes: int = 25 * 1024 * 1024
    allowed_image_types: list[str] = Field(
        default_factory=lambda: ["image/jpeg", "image/png", "image/webp", "image/tiff"]
    )
    enable_ocr: bool = True
    decision_min_confidence: float = 0.0
    sync_enabled: bool = False
    central_api_url: str | None = None
    central_api_token: str | None = None
    sync_batch_size: int = 50
    sync_max_attempts: int = 12

    # --- email alerts + password reset mail ---------------------------
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_from: str = "banknoteai@localhost"
    smtp_use_tls: bool = True
    portal_base_url: str = "http://127.0.0.1:5080"
    password_reset_token_ttl_seconds: int = 1800

    # --- automatic ingestion (folder watcher -> analyze pipeline) -----
    auto_ingest_enabled: bool = False
    auto_ingest_interval_seconds: int = 60
    watch_dir: Path | None = None
    # Fallback profile for auto-ingest when OCR detects no currency; when
    # routing OCR is enabled, each image is routed to its best enabled
    # profile automatically (exact > same currency > this fallback).
    auto_profile_key: str = "BDT:100:2023"
    auto_device_serial: str = "AUTO-INGEST-01"
    auto_user_username: str = "admin"
    ocr_backfill_enabled: bool = True
    ocr_backfill_interval_seconds: int = 300
    ocr_backfill_batch: int = 5

    @field_validator("env")
    @classmethod
    def _known_env(cls, value: str) -> str:
        if value not in {"dev", "test", "staging", "prod"}:
            raise ValueError("env must be one of dev/test/staging/prod")
        return value

    @model_validator(mode="after")
    def _production_hardening(self) -> Settings:
        if self.env == "prod":
            weak = {
                "jwt_secret": "dev-only-change-me-at-least-32-bytes",
                "evidence_encryption_key": "dev-only-evidence-key-change-me",
                "device_enrolment_token": "dev-only-enrolment-token",
            }
            for name, value in weak.items():
                if getattr(self, name) == value:
                    raise ValueError(f"{name} must be overridden in production")
            if not self.require_mtls:
                raise ValueError("require_mtls must be enabled in production")
            if not all((self.tls_certfile, self.tls_keyfile, self.tls_ca_certs)):
                raise ValueError("production requires server certificate, key and client CA paths")
            if not self.bootstrap_token or len(self.bootstrap_token) < 32:
                raise ValueError("production requires a bootstrap token of at least 32 characters")
            if len(self.jwt_secret.encode()) < 32:
                raise ValueError("jwt_secret must contain at least 32 bytes")
            if not self.pinned_model_public_keys:
                raise ValueError("at least one pinned model signing key is required in production")
        if self.sync_enabled and not self.central_api_url:
            raise ValueError("central_api_url is required when sync is enabled")
        if self.auto_ingest_enabled and not self.watch_dir:
            raise ValueError("watch_dir is required when auto-ingest is enabled")
        if self.auto_ingest_interval_seconds < 5:
            raise ValueError("auto_ingest_interval_seconds must be at least 5")
        if self.ocr_backfill_interval_seconds < 30:
            raise ValueError("ocr_backfill_interval_seconds must be at least 30")
        if not 1 <= self.ocr_backfill_batch <= 50:
            raise ValueError("ocr_backfill_batch must be within [1, 50]")
        if self.require_mtls and not all((self.tls_certfile, self.tls_keyfile, self.tls_ca_certs)):
            raise ValueError("mTLS requires server certificate, key and client CA paths")
        return self

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def smtp_configured(self) -> bool:
        return bool(self.smtp_host)


@lru_cache
def get_settings() -> Settings:
    return Settings()
