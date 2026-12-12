"""FastAPI application factory for BankNoteAI.

Creates the ASGI application, registers routers, middleware, exception handlers
and the lifespan context (database schema init, profile seeding).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..application.users import UserConflictError, UserNotFoundError
from ..config import Settings, get_settings
from ..domain.errors import AuthenticationFailedError, NotAuthorizedError, PolicyViolation
from ..infrastructure.db.session import (
    assert_schema_current,
    create_engine_from_settings,
    create_session_factory,
    init_schema,
)
from ..infrastructure.db.uow import SqlUnitOfWork
from ..infrastructure.registry_provider import seed_profiles
from .v1 import agent_ws as v1_agent_ws
from .v1 import approvals as v1_approvals
from .v1 import audit as v1_audit
from .v1 import auth as v1_auth
from .v1 import captures as v1_captures
from .v1 import decisions as v1_decisions
from .v1 import devices as v1_devices
from .v1 import learning as v1_learning
from .v1 import models as v1_models
from .v1 import registry as v1_registry
from .v1 import review as v1_review
from .v1 import sync as v1_sync
from .v1 import system as v1_system
from .v1 import users as v1_users


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: initialise the database schema on startup."""
    settings = app.state.settings
    engine = create_engine_from_settings(settings)
    if settings.env in {"dev", "test"}:
        init_schema(engine)
        seed_profiles(create_session_factory(engine), settings.registry_dir)
    # Fail loudly on schema drift (e.g. a create_all-era database missing later
    # migration columns) instead of 500s on the first authenticated request.
    assert_schema_current(engine)
    app.state.session_factory = create_session_factory(engine)

    auto_task = None
    auto_stop = None
    cron_jobs: list = []
    uow_factory = lambda: SqlUnitOfWork(app.state.session_factory)  # noqa: E731
    if settings.auto_ingest_enabled and settings.watch_dir:
        from ..application.alerts import AlertService
        from ..application.authentication import AuthenticationService
        from ..application.auto_ingest import (
            AutoIngestService,
            OcrBackfillService,
            build_auto_pipeline,
        )
        from ..application.cron import CronJob
        from ..application.learning import LearningService
        from ..domain.decision import DecisionEngine
        from ..infrastructure.registry_provider import DbProfileProvider
        from ..infrastructure.security.crypto import AesGcmCipher
        from ..infrastructure.storage.evidence import EncryptedEvidenceStore

        factory = app.state.session_factory
        store = EncryptedEvidenceStore(
            settings.evidence_dir, AesGcmCipher(settings.evidence_encryption_key)
        )
        authentication = AuthenticationService(
            uow_factory=uow_factory,
            profiles=DbProfileProvider(factory, settings.registry_dir),
            pipeline=build_auto_pipeline(factory, settings),
            evidence_store=store,
            min_confidence=settings.decision_min_confidence,
            engine=DecisionEngine(),
            max_upload_bytes=settings.max_upload_bytes,
            allowed_image_types=settings.allowed_image_types,
            alerts=AlertService(uow_factory, settings),
        )
        ingest = AutoIngestService(
            uow_factory=uow_factory,
            authentication=authentication,
            watch_dir=settings.watch_dir,
            profile_key=settings.auto_profile_key,
            device_serial=settings.auto_device_serial,
            username=settings.auto_user_username,
            interval_seconds=settings.auto_ingest_interval_seconds,
            profile_provider=authentication.profiles,
            route_by_ocr=settings.enable_ocr,
        )
        cron_jobs.append(
            CronJob("folder-ingest", settings.auto_ingest_interval_seconds, ingest.scan_once)
        )
        if settings.ocr_backfill_enabled:
            backfill = OcrBackfillService(
                uow_factory,
                authentication,
                LearningService(
                    uow_factory,
                    evidence_store=store,
                    enable_ocr=settings.enable_ocr,
                    max_upload_bytes=settings.max_upload_bytes,
                    allowed_image_types=settings.allowed_image_types,
                    export_root=settings.dataset_export_dir,
                ),
                username=settings.auto_user_username,
                batch_size=settings.ocr_backfill_batch,
            )
            cron_jobs.append(
                CronJob("ocr-backfill", settings.ocr_backfill_interval_seconds, backfill.run_once)
            )
    if settings.sync_enabled and settings.central_api_url:
        from ..application.cron import CronJob
        from ..application.sync import HttpSyncTransport, SyncService

        sync_service = SyncService(uow_factory=uow_factory, max_attempts=settings.sync_max_attempts)
        transport = HttpSyncTransport(settings.central_api_url, token=settings.central_api_token)
        cron_jobs.append(
            CronJob(
                "sync-flush",
                300,
                lambda: sync_service.flush(transport, batch_size=settings.sync_batch_size),
            )
        )
    if cron_jobs:
        import asyncio

        from ..application.cron import CronScheduler, apply_persisted_states

        scheduler = CronScheduler(cron_jobs)
        apply_persisted_states(scheduler, uow_factory)
        app.state.cron_scheduler = scheduler
        app.state.cron_job_factories = {
            job.name: (
                lambda job=job: CronJob(job.name, job.interval_seconds, job.action, job.enabled)
            )
            for job in cron_jobs
        }
        auto_stop = asyncio.Event()
        app.state.auto_ingest_stop = auto_stop
        auto_task = asyncio.create_task(scheduler.run_loop(auto_stop))
    try:
        yield
    finally:
        if auto_stop is not None:
            auto_stop.set()
        if auto_task is not None:
            auto_task.cancel()
        engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    app = FastAPI(
        title="BankNoteAI Authentication API",
        description=(
            "Evidence-based banknote authentication platform for banking "
            "counter operations. Exposes capture, verification, registry, "
            "model management, audit and synchronisation endpoints."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.dependency_overrides[get_settings] = lambda: settings

    @app.get("/health", tags=["operations"])
    def health():
        from sqlalchemy import text

        database_ok = True
        factory = getattr(app.state, "session_factory", None)
        if factory is not None:
            try:
                with factory() as session:
                    session.execute(text("SELECT 1"))
            except Exception:  # noqa: BLE001 - health must report, not crash
                database_ok = False
        return JSONResponse(
            status_code=200 if database_ok else 503,
            content={
                "status": "ok" if database_ok else "degraded",
                "version": app.version,
                "database": "ok" if database_ok else "error",
                "assurance_level": "SCREENING_ONLY",
                "commercial_authentication_enabled": False,
            },
        )

    # ------------------------------------------------------------------
    # Middleware
    # ------------------------------------------------------------------
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.allowed_hosts,
    )

    # ------------------------------------------------------------------
    # Exception handlers
    # ------------------------------------------------------------------
    @app.exception_handler(PolicyViolation)
    async def policy_exception_handler(request, exc):
        code = (
            409
            if isinstance(exc, UserConflictError)
            else 404
            if isinstance(exc, UserNotFoundError)
            else 400
        )
        return JSONResponse(status_code=code, content={"error": str(exc), "status_code": code})

    @app.exception_handler(NotAuthorizedError)
    async def permission_exception_handler(request, exc):
        return JSONResponse(
            status_code=403, content={"error": "permission denied", "status_code": 403}
        )

    @app.exception_handler(AuthenticationFailedError)
    async def authentication_exception_handler(request, exc):
        return JSONResponse(status_code=401, content={"error": str(exc), "status_code": 401})

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request, exc):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.detail, "status_code": exc.status_code},
            headers=exc.headers,
        )

    @app.exception_handler(SQLAlchemyError)
    async def sqlalchemy_exception_handler(request, exc):
        return JSONResponse(
            status_code=500,
            content={"error": "database error", "status_code": 500},
        )

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    app.include_router(v1_auth.router, prefix="/api/v1/auth", tags=["auth"])
    app.include_router(v1_decisions.router, prefix="/api/v1/decisions", tags=["decisions"])
    app.include_router(v1_registry.router, prefix="/api/v1/registry", tags=["registry"])
    app.include_router(v1_models.router, prefix="/api/v1/models", tags=["models"])
    app.include_router(v1_audit.router, prefix="/api/v1/audit", tags=["audit"])
    app.include_router(v1_devices.router, prefix="/api/v1/devices", tags=["devices"])
    app.include_router(v1_sync.router, prefix="/api/v1/sync", tags=["sync"])
    app.include_router(v1_review.router, prefix="/api/v1/review", tags=["review"])
    app.include_router(v1_approvals.router, prefix="/api/v1/approvals", tags=["approvals"])
    app.include_router(v1_users.router, prefix="/api/v1/users", tags=["users"])
    app.include_router(v1_captures.router, prefix="/api/v1/captures", tags=["captures"])
    app.include_router(v1_agent_ws.router, prefix="/api/v1/agent", tags=["agent"])
    app.include_router(v1_learning.router, prefix="/api/v1", tags=["learning", "ocr"])
    app.include_router(v1_system.router, prefix="/api/v1/system", tags=["system"])

    # ------------------------------------------------------------------
    # Custom OpenAPI schema with bearer auth
    # ------------------------------------------------------------------
    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        openapi_schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = custom_openapi

    return app


app = create_app()


def main() -> None:
    import ssl

    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "banknoteai.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level.lower(),
        ssl_certfile=str(settings.tls_certfile) if settings.tls_certfile else None,
        ssl_keyfile=str(settings.tls_keyfile) if settings.tls_keyfile else None,
        ssl_ca_certs=str(settings.tls_ca_certs) if settings.tls_ca_certs else None,
        ssl_cert_reqs=ssl.CERT_REQUIRED if settings.require_mtls else ssl.CERT_NONE,
    )
