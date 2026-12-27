import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Before importing the models: no telemetry, and no lookups once the weights are on disk.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from loguru import logger
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from app.adapters.kokoro import load_kokoro
from app.adapters.ollama import prepare_tutor_model
from app.adapters.whisper import load_whisper, transcribe
from app.core import gpu
from app.core.config import settings
from app.modules.tutor.service import build_instructions
from app.pipeline.bot import Models, run_bot

# Pipecat writes transcripts at DEBUG level and the logs must not contain them.
logger.remove()
logger.add(sys.stderr, level="INFO")


def _load_speech_models():
    gpu.load_cuda_libraries()
    whisper = load_whisper(settings.whisper_model, settings.models_dir)
    transcribe(whisper, np.zeros(16000, dtype=np.float32))
    kokoro = load_kokoro(settings.models_dir)
    for line in ("Hi there!", "How was your day at work?", "Oh, you went to the mountains with your family!"):
        kokoro.create(line, voice=settings.tutor_voice, lang="en-us")
    return whisper, kokoro


@asynccontextmanager
async def lifespan(app: FastAPI):
    whisper, kokoro = await asyncio.to_thread(_load_speech_models)
    llm = await prepare_tutor_model(
        settings.ollama_url, settings.llm_model, settings.llm_context, build_instructions(settings.level)
    )
    app.state.models = Models(whisper, kokoro, llm)
    app.state.rtc = SmallWebRTCRequestHandler()
    app.state.sessions = set()
    logger.info(f"models ready, GPU memory: {gpu.memory_mb()}")
    yield
    await app.state.rtc.close()


app = FastAPI(title="Fluye", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.get("/api/v1/health")
def health(request: Request):
    return {
        "status": "ok",
        "models": {
            "whisper": settings.whisper_model,
            "llm": request.app.state.models.llm_name,
            "voice": settings.tutor_voice,
        },
        "gpu_memory_mb": gpu.memory_mb(),
    }


@app.post("/api/v1/rtc/offer")
async def rtc_offer(offer: SmallWebRTCRequest, request: Request):
    state = request.app.state

    async def start(connection):
        task = asyncio.create_task(run_bot(connection, state.models))
        state.sessions.add(task)
        task.add_done_callback(state.sessions.discard)

    return await state.rtc.handle_web_request(offer, start)


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
