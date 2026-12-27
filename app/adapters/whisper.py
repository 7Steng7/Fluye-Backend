import asyncio
from collections.abc import AsyncGenerator, Callable
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from app.pipeline.warmer import keep_warm

# Receives the audio of each segment and its words, for the history and the pronunciation.
OnSegment = Callable[[np.ndarray, list], None]
_SILENCE = np.zeros(1600, dtype=np.float32)


def load_whisper(name: str, models_dir: Path) -> WhisperModel:
    return WhisperModel(
        name, device="cuda", compute_type="int8_float16",
        download_root=str(models_dir / "whisper"), local_files_only=True,
    )


def transcribe(model: WhisperModel, audio: np.ndarray, max_no_speech: float = 0.6) -> tuple[str, list]:
    """Returns the text and its words with their times, which pronunciation needs."""
    segments, _ = model.transcribe(
        audio, language="en", beam_size=1, word_timestamps=True, condition_on_previous_text=False
    )
    kept = [s for s in segments if s.no_speech_prob < max_no_speech]
    return "".join(s.text for s in kept).strip(), [w for s in kept for w in s.words or []]


class LocalWhisperSTT(WhisperSTTService):
    """Pipecat service over a model that is loaded once and shared by every session."""

    def __init__(self, model: WhisperModel, name: str, on_segment: OnSegment, **kwargs):
        self._on_segment = on_segment
        self._shared_model = model
        self._warmer: asyncio.Task | None = None
        super().__init__(settings=self.Settings(model=name, language=Language.EN), **kwargs)

    def _load(self):
        self._model = self._shared_model

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, VADUserStartedSpeakingFrame) and self._warmer is None:
            self._warmer = self.create_task(keep_warm(lambda: transcribe(self._shared_model, _SILENCE)))
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._stop_warmer()
        await super().process_frame(frame, direction)

    async def cleanup(self):
        await self._stop_warmer()
        await super().cleanup()

    async def _stop_warmer(self) -> None:
        if self._warmer:
            task, self._warmer = self._warmer, None
            await self.cancel_task(task)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None]:
        await self.start_processing_metrics()
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        text, words = await asyncio.to_thread(transcribe, self._shared_model, samples)
        await self.stop_processing_metrics()
        if text:
            self._on_segment(samples, words)
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.EN)
