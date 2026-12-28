import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager

import numpy as np
from fastapi import FastAPI
from loguru import logger

from app.adapters.kokoro import load_kokoro
from app.adapters.ollama import is_open, prepare_tutor_model
from app.adapters.phonemes import PhonemeRecognizer
from app.adapters.whisper import load_whisper, transcribe
from app.core import gpu
from app.core.config import settings
from app.modules.tutor.service import build_instructions
from app.pipeline.bot import Models

STEPS = ("speech_to_text", "tutor_voice", "pronunciation", "tutor")


@contextmanager
def step(app: FastAPI, name: str) -> Iterator[None]:
    """Keeps the state of each model, which the interface shows while it waits."""
    app.state.steps[name] = "loading"
    try:
        yield
    except Exception:
        app.state.steps[name] = "error"
        raise
    app.state.steps[name] = "ready"


def _whisper():
    gpu.load_cuda_libraries()
    whisper = load_whisper(settings.whisper_model, settings.models_dir)
    transcribe(whisper, np.zeros(16000, dtype=np.float32))
    return whisper


def _kokoro():
    kokoro = load_kokoro(settings.models_dir)
    for line in ("Hi there!", "How was your day at work?", "Oh, you went to the mountains with your family!"):
        kokoro.create(line, voice="af_heart", lang="en-us")
    return kokoro


def _phonemes():
    phonemes = PhonemeRecognizer(settings.models_dir)
    phonemes.heard(np.zeros(16000, dtype=np.float32))
    return phonemes


async def wait_for_ollama(app: FastAPI, check: Callable[[], Awaitable[bool]], every: float = 2) -> None:
    """Ollama is another program: the user may open it after Fluye."""
    while not await check():
        app.state.steps["tutor"] = "error"
        await asyncio.sleep(every)


async def _load(app: FastAPI) -> None:
    with step(app, "speech_to_text"):
        whisper = await asyncio.to_thread(_whisper)
    with step(app, "tutor_voice"):
        kokoro = await asyncio.to_thread(_kokoro)
    with step(app, "pronunciation"):
        phonemes = await asyncio.to_thread(_phonemes)
    await wait_for_ollama(app, lambda: is_open(settings.ollama_url))
    with step(app, "tutor"):
        llm = await prepare_tutor_model(
            settings.ollama_url, settings.llm_model, settings.llm_context, build_instructions("B1")
        )
    app.state.models = Models(whisper, kokoro, phonemes, llm)
    logger.info(f"models ready, GPU memory: {gpu.memory_mb()}")


@asynccontextmanager
async def load_models(app: FastAPI) -> AsyncIterator[None]:
    """Loads the models in the background, so the page can show how it is going."""
    app.state.steps = dict.fromkeys(STEPS, "waiting")

    async def load() -> None:
        try:
            await _load(app)
        except Exception as error:  # noqa: BLE001 - the interface tells which model failed
            logger.error(f"the models could not be loaded: {type(error).__name__}: {error}")

    task = asyncio.create_task(load())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
