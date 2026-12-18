import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.errors import install_error_handlers
from app.api.internal import router as internal_router
from app.api.request_id import install_request_id
from app.api.v1 import main_router
from app.archive.media import MediaServer
from app.archive.storage import ClipStorage
from app.config import get_settings
from app.db.session import (
    build_engine,
    check_app_role_is_limited,
    create_session_factory,
)
from app.realtime.hub import Hub
from app.realtime.listener import Listener, listen_dsn

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The app's own logs (requests, workers' reports, warnings) at INFO;
        # uvicorn sets up only its own loggers. A no-op where logging is set
        # up already (tests).
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
        # Validate settings/.env at startup; the lifespan creates the
        # DB engine once at startup and closes it at shutdown.
        settings = get_settings()
        engine = build_engine(settings)
        listening: asyncio.Task[None] | None = None
        try:
            await check_app_role_is_limited(engine)
            sessions = create_session_factory(engine)
            app.state.engine = engine
            app.state.session_factory = sessions
            # Clips are streamed out through BE, never linked to (§13.6).
            app.state.clip_storage = ClipStorage.from_settings(settings)
            # Camera changes go to the media server at once (media_sync).
            app.state.media_server = MediaServer.from_settings(settings)
            # Realtime (SRS §9): each API process listens for committed
            # changes and pushes them to its own connected clients.
            app.state.hub = Hub()
            app.state.listener = Listener(app.state.hub, listen_dsn(settings), sessions)
            listening = asyncio.create_task(app.state.listener.run())
            yield
        finally:
            if listening is not None:
                listening.cancel()
                # Whatever the task ended with, the engine is still closed.
                await asyncio.gather(listening, return_exceptions=True)
            storage = getattr(app.state, "clip_storage", None)
            if storage is not None:
                storage.close()
            media = getattr(app.state, "media_server", None)
            if media is not None:
                await media.aclose()
            await engine.dispose()

    app = FastAPI(lifespan=lifespan)
    install_error_handlers(app)
    install_request_id(app)
    app.include_router(main_router)
    app.include_router(internal_router)

    return app


app = create_app()
