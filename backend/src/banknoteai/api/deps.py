"""Dependency injection providers for the FastAPI application."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import sessionmaker

from ..application.acquisition import AcquisitionService
from ..application.alerts import AlertService
from ..application.approvals import ApprovalService
from ..application.audit import AuditService
from ..application.auth import AuthService, DeviceService
from ..application.authentication import AuthenticationService, ReviewService
from ..application.learning import LearningService
from ..application.models import ModelService
from ..application.registry import RegistryService
from ..application.sync import SyncService
from ..application.users import UserManagementService
from ..config import Settings, get_settings
from ..domain.decision import DecisionEngine
from ..infrastructure.db.uow import SqlUnitOfWork
from ..infrastructure.registry_provider import DbProfileProvider
from ..infrastructure.security.jwt import JwtIssuer
from ..infrastructure.storage.evidence import AesGcmCipher, EncryptedEvidenceStore, ModelBundleStore
from ..vision.pipeline import VisionPipeline
from ..vision.templates import FileSystemTemplateRepository

security = HTTPBearer(auto_error=False)


def session_factory_provider(request: Request) -> sessionmaker:
    return request.app.state.session_factory


def uow_factory_provider(
    factory: Annotated[sessionmaker, Depends(session_factory_provider)],
) -> Callable[[], SqlUnitOfWork]:
    return lambda: SqlUnitOfWork(factory)


def user_management_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
) -> UserManagementService:
    return UserManagementService(uow_factory)


def evidence_store_provider(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EncryptedEvidenceStore:
    return EncryptedEvidenceStore(
        settings.evidence_dir, AesGcmCipher(settings.evidence_encryption_key)
    )


def model_bundle_store_provider(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelBundleStore:
    return ModelBundleStore(settings.models_dir)


def profile_provider_provider(
    factory: Annotated[sessionmaker, Depends(session_factory_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DbProfileProvider:
    return DbProfileProvider(factory, settings.registry_dir)


def vision_pipeline_provider(
    provider: Annotated[DbProfileProvider, Depends(profile_provider_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
    factory: Annotated[sessionmaker, Depends(session_factory_provider)],
    store: Annotated[ModelBundleStore, Depends(model_bundle_store_provider)],
) -> VisionPipeline:
    import logging

    from ..infrastructure.security.crypto import sha256_hex
    from ..vision.anomaly import PaDiMRuntime, PatchCoreRuntime
    from ..vision.onnx import OnnxRuntime

    service = ModelService(
        lambda: SqlUnitOfWork(factory),
        bundle_store=store,
        pinned_public_keys=settings.pinned_model_public_keys,
        require_commercial_release=settings.env in ("prod", "production", "staging"),
    )
    runtimes = {}
    for kind in ("classifier", "anomaly", "authenticity"):
        active = service.active(kind)
        if active is None:
            continue
        try:
            service.verify_for_activation(active)
            if sha256_hex(store.get(active.storage_key)) != active.sha256:
                raise ValueError("active model artifact digest mismatch")
            runtime_config = active.manifest.get("runtime", {})
            if runtime_config.get("model_type") == "patchcore":
                runtimes[kind] = PatchCoreRuntime(store.path(active.storage_key), active.manifest)
            elif runtime_config.get("model_type") == "padim":
                runtimes[kind] = PaDiMRuntime(store.path(active.storage_key), active.manifest)
            else:
                runtimes[kind] = OnnxRuntime(store.path(active.storage_key), active.manifest)
        except Exception:
            logging.getLogger(__name__).exception("active %s model could not be loaded", kind)
    return VisionPipeline(
        templates=FileSystemTemplateRepository(settings.templates_dir),
        enable_ocr=settings.enable_ocr,
        classifier=runtimes.get("classifier"),
        anomaly=runtimes.get("anomaly"),
        authenticity=runtimes.get("authenticity"),
    )


def jwt_issuer_provider(settings: Annotated[Settings, Depends(get_settings)]) -> JwtIssuer:
    return JwtIssuer(settings)


def auth_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    issuer: Annotated[JwtIssuer, Depends(jwt_issuer_provider)],
) -> AuthService:
    return AuthService(uow_factory=uow_factory, tokens=issuer)


def device_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DeviceService:
    return DeviceService(uow_factory=uow_factory, settings=settings)


def acquisition_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    profiles: Annotated[DbProfileProvider, Depends(profile_provider_provider)],
    store: Annotated[EncryptedEvidenceStore, Depends(evidence_store_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AcquisitionService:
    return AcquisitionService(
        uow_factory=uow_factory,
        profiles=profiles,
        evidence_store=store,
        max_upload_bytes=settings.max_upload_bytes,
        allowed_image_types=settings.allowed_image_types,
    )


def authentication_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    profiles: Annotated[DbProfileProvider, Depends(profile_provider_provider)],
    pipeline: Annotated[VisionPipeline, Depends(vision_pipeline_provider)],
    store: Annotated[EncryptedEvidenceStore, Depends(evidence_store_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuthenticationService:
    return AuthenticationService(
        uow_factory=uow_factory,
        profiles=profiles,
        pipeline=pipeline,
        evidence_store=store,
        min_confidence=settings.decision_min_confidence,
        engine=DecisionEngine(),
        max_upload_bytes=settings.max_upload_bytes,
        allowed_image_types=settings.allowed_image_types,
        alerts=AlertService(uow_factory, settings),
    )


def learning_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    store: Annotated[EncryptedEvidenceStore, Depends(evidence_store_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> LearningService:
    return LearningService(
        uow_factory=uow_factory,
        evidence_store=store,
        enable_ocr=settings.enable_ocr,
        max_upload_bytes=settings.max_upload_bytes,
        allowed_image_types=settings.allowed_image_types,
        export_root=settings.dataset_export_dir,
    )


def review_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
) -> ReviewService:
    return ReviewService(uow_factory=uow_factory)


def registry_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    provider: Annotated[DbProfileProvider, Depends(profile_provider_provider)],
) -> RegistryService:
    return RegistryService(uow_factory=uow_factory, provider=provider)


def model_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    bundle_store: Annotated[ModelBundleStore, Depends(model_bundle_store_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelService:
    return ModelService(
        uow_factory=uow_factory,
        bundle_store=bundle_store,
        pinned_public_keys=settings.pinned_model_public_keys,
        require_commercial_release=settings.env in ("prod", "production", "staging"),
    )


def approval_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    registry: Annotated[RegistryService, Depends(registry_service)],
    model: Annotated[ModelService, Depends(model_service)],
) -> ApprovalService:
    return ApprovalService(uow_factory=uow_factory, registry_service=registry, model_service=model)


def audit_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
) -> AuditService:
    return AuditService(uow_factory=uow_factory)


def sync_service(
    uow_factory: Annotated[Callable[[], SqlUnitOfWork], Depends(uow_factory_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SyncService:
    service = SyncService(uow_factory=uow_factory, max_attempts=settings.sync_max_attempts)
    service.settings = settings
    return service


async def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
    auth: Annotated[AuthService, Depends(auth_service)],
) -> object:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        claims = auth.tokens.decode(credentials.credentials, expected_type="access")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    with auth.uow_factory() as uow:
        user = uow.users.get(claims["sub"])
        if user is None or not user.active:
            raise HTTPException(status_code=401, detail="user is no longer active")
        if claims.get("ver", 0) != user.auth_version:
            raise HTTPException(status_code=401, detail="session has been revoked")
        if user.must_change_password and request.url.path not in (
            "/api/v1/auth/me",
            "/api/v1/auth/password",
        ):
            raise HTTPException(status_code=403, detail="password change required")
        return user


def require_permission(*required: str):
    """Authorize from the current database role, never from caller-supplied claims."""
    from ..infrastructure.security.rbac import permissions_for

    def checker(user: Annotated[object, Depends(get_current_user)]) -> object:
        if not set(required).issubset(permissions_for(user.role)):
            raise HTTPException(status_code=403, detail="permission denied")
        return user

    return checker
