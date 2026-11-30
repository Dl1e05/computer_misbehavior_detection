from fastapi import APIRouter

from app.api.v1.auth import router as auth_router
from app.api.v1.health import router as health_router

main_router = APIRouter(prefix="/api/v1")
main_router.include_router(health_router)
main_router.include_router(auth_router)

__all__ = ["main_router"]
