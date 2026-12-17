from fastapi import APIRouter

from app.api.v1.analytics import router as analytics_router
from app.api.v1.assistant import router as assistant_router
from app.api.v1.audit import router as audit_router
from app.api.v1.auth import router as auth_router
from app.api.v1.billing import router as billing_router
from app.api.v1.cameras import router as cameras_router
from app.api.v1.clips import router as clips_router
from app.api.v1.diagnostics import router as diagnostics_router
from app.api.v1.face_db import consents_router
from app.api.v1.face_db import router as face_db_router
from app.api.v1.health import router as health_router
from app.api.v1.identifications import router as identifications_router
from app.api.v1.incidents import router as incidents_router
from app.api.v1.ml import router as ml_router
from app.api.v1.realtime import router as realtime_router
from app.api.v1.zones import router as zones_router

main_router = APIRouter(prefix="/api/v1")
main_router.include_router(health_router)
main_router.include_router(auth_router)
main_router.include_router(incidents_router)
main_router.include_router(identifications_router)
main_router.include_router(clips_router)
main_router.include_router(cameras_router)
main_router.include_router(zones_router)
main_router.include_router(analytics_router)
main_router.include_router(diagnostics_router)
main_router.include_router(audit_router)
main_router.include_router(face_db_router)
main_router.include_router(consents_router)
main_router.include_router(ml_router)
main_router.include_router(realtime_router)
main_router.include_router(billing_router)
main_router.include_router(assistant_router)

__all__ = ["main_router"]
