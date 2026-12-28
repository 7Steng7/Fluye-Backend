import asyncio
import io
import wave
from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService


def load_kokoro(models_dir: Path) -> Kokoro:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    # By default the memory arena doubles each time it grows, which wastes about 300 MB.
    cuda = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
    session = ort.InferenceSession(
        str(models_dir / "kokoro" / "kokoro-v1.0.onnx"), options, providers=[cuda, "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("Kokoro could not start on the GPU")
    return Kokoro.from_session(_ShrinkingSession(session), str(models_dir / "kokoro" / "voices-v1.0.bin"))


class _ShrinkingSession:
    """Gives unused GPU memory back after each sentence; otherwise it grows with every new length."""

    def __init__(self, session: ort.InferenceSession):
        self._session = session
        self._options = ort.RunOptions()
        self._options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")

    def run(self, outputs, inputs):
        return self._session.run(outputs, inputs, self._options)

    def __getattr__(self, name):
        return getattr(self._session, name)


def _pcm(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes()


def to_wav(model: Kokoro, text: str, voice: str) -> bytes:
    samples, rate = model.create(text, voice=voice, lang="en-us")
    file = io.BytesIO()
    with wave.open(file, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(_pcm(samples))
    return file.getvalue()


class LocalKokoroTTS(TTSService):
    """Pipecat service over a Kokoro model loaded once on the GPU."""

    def __init__(self, model: Kokoro, voice: str, on_sentence: Callable[[str], Awaitable[None]], **kwargs):
        super().__init__(
            push_start_frame=True, push_stop_frames=True,
            settings=TTSSettings(model="kokoro-v1.0", voice=voice, language="en-us"), **kwargs,
        )
        self._kokoro = model
        self._voice = voice
        self._on_sentence = on_sentence

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None]:
        try:
            samples, rate = await asyncio.to_thread(
                self._kokoro.create, text, voice=self._voice, lang="en-us"
            )
        except Exception as error:  # noqa: BLE001 - a failed sentence must not end the session
            yield ErrorFrame(error=f"Kokoro failed: {type(error).__name__}")
            return
        finally:
            await self.stop_ttfb_metrics()
        await self._on_sentence(text)
        yield TTSAudioRawFrame(audio=_pcm(samples), sample_rate=rate, num_channels=1, context_id=context_id)
