import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from loguru import logger

from app.adapters.kokoro import load_kokoro
from app.adapters.ollama import prepare_tutor_model
from app.adapters.phonemes import PhonemeRecognizer
from app.adapters.whisper import load_whisper, transcribe
from app.core import gpu
from app.core.config import settings
from app.modules.tutor.service import build_instructions
from app.pipeline.bot import Models


def _load_speech_models():
    gpu.load_cuda_libraries()
    whisper = load_whisper(settings.whisper_model, settings.models_dir)
    transcribe(whisper, np.zeros(16000, dtype=np.float32))
    kokoro = load_kokoro(settings.models_dir)
    for line in ("Hi there!", "How was your day at work?", "Oh, you went to the mountains with your family!"):
        kokoro.create(line, voice="af_heart", lang="en-us")
    phonemes = PhonemeRecognizer(settings.models_dir)
    phonemes.heard(np.zeros(16000, dtype=np.float32))
    return whisper, kokoro, phonemes


@asynccontextmanager
async def load_models(app: FastAPI) -> AsyncIterator[None]:
    whisper, kokoro, phonemes = await asyncio.to_thread(_load_speech_models)
    llm = await prepare_tutor_model(
        settings.ollama_url, settings.llm_model, settings.llm_context, build_instructions("B1")
    )
    app.state.models = Models(whisper, kokoro, phonemes, llm)
    logger.info(f"models ready, GPU memory: {gpu.memory_mb()}")
    yield
