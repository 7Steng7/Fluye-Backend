import asyncio
import mimetypes
import os
import sys
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path

# Before importing the models: no telemetry, and no lookups once the weights are on disk.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from loguru import logger
from pipecat.transports.smallwebrtc.request_handler import SmallWebRTCRequest, SmallWebRTCRequestHandler

from app.core import gpu
from app.core.config import settings
from app.core.db import create_database
from app.core.errors import register_error_handlers
from app.core.migrations import upgrade
from app.modules.progress.router import router as progress_router
from app.modules.sessions.router import router as sessions_router
from app.modules.sessions.service import SessionsService
from app.modules.settings.router import router as settings_router
from app.modules.tutor.router import router as tutor_router
from app.pipeline.bot import run_bot
from app.pipeline.runtime import load_models

# Windows may have another type for .js in its registry, and browsers would refuse to run it.
mimetypes.add_type("text/javascript", ".js")
# The browser itself blocks anything that is not in this computer.
_LOCAL_ONLY = "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; frame-ancestors 'none'"

# Pipecat writes transcripts at DEBUG level and the logs must not contain them.
logger.remove()
logger.add(sys.stderr, level="INFO")


def create_app(
    data_dir: Path = settings.data_dir,
    models_lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]] = load_models,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = data_dir / "fluye.db"
        await asyncio.to_thread(upgrade, path)
        app.state.database = create_database(path)
        app.state.audio_dir = data_dir / "audio"
        app.state.models = None
        app.state.steps = {}
        app.state.rtc = SmallWebRTCRequestHandler()
        app.state.bots = set()
        async with app.state.database.session() as db:
            await SessionsService(db).close_abandoned()
        async with models_lifespan(app):
            yield
            await app.state.rtc.close()
            await asyncio.gather(*app.state.bots, return_exceptions=True)
        await app.state.database.engine.dispose()

    app = FastAPI(title="Fluye", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    register_error_handlers(app)
    app.include_router(settings_router, prefix="/api/v1")
    app.include_router(sessions_router, prefix="/api/v1")
    app.include_router(progress_router, prefix="/api/v1")
    app.include_router(tutor_router, prefix="/api/v1")
    app.add_api_route("/api/v1/health", health, methods=["GET"])
    app.add_api_route("/api/v1/rtc/offer", rtc_offer, methods=["POST"])
    app.add_api_route("/{path:path}", interface, methods=["GET"], include_in_schema=False)
    return app


def health(request: Request):
    models, steps = request.app.state.models, request.app.state.steps
    return {
        "status": "ok" if models else "error" if "error" in steps.values() else "loading",
        "steps": steps,
        "models": {"whisper": settings.whisper_model, "llm": models.llm_name} if models else None,
        "gpu_name": gpu.name(),
        "gpu_memory_mb": gpu.memory_mb(),
    }


async def rtc_offer(offer: SmallWebRTCRequest, request: Request):
    """Connects the browser. `request_data.session_id` picks a session; without it, one is created."""
    state = request.app.state
    if state.models is None:
        raise HTTPException(503, "The models are not loaded")
    session_id = offer.request_data.get("session_id") if isinstance(offer.request_data, dict) else None
    async with state.database.session() as db:
        service = SessionsService(db)
        if session_id is None:
            session = await service.open(
                topic=None, llm_model=settings.llm_model, stt_model=settings.whisper_model
            )
        else:
            session = await service.get(session_id)
            if session.ended_at:
                raise HTTPException(409, "The session has already ended")

    async def start(connection):
        task = asyncio.create_task(run_bot(connection, state.models, state.database, session, state.audio_dir))
        state.bots.add(task)
        task.add_done_callback(state.bots.discard)

    return await state.rtc.handle_web_request(offer, start)


def interface(path: str):
    """The built interface: its files, and index.html for the routes that React resolves."""
    folder = settings.frontend_dir.resolve()
    if not (folder / "index.html").is_file():
        if path:
            raise HTTPException(404)
        return FileResponse(Path(__file__).parent / "static" / "index.html")
    file = (folder / path).resolve()
    if path.startswith(("api/", "assets/")) and not file.is_file():
        raise HTTPException(404)
    if not file.is_relative_to(folder) or not file.is_file():
        file = folder / "index.html"
    return FileResponse(file, headers={"Content-Security-Policy": _LOCAL_ONLY})


app = create_app()
