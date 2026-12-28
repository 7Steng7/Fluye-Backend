import asyncio
import wave
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from app.core.db import Database, utc_now
from app.modules.sessions.service import NewTurn, SessionsService

RATE = 16000


@dataclass
class Segment:
    """A stretch of speech between two silences, with the words Whisper heard in it."""

    audio: np.ndarray
    words: list[Any]
    ended_at: datetime

    @property
    def speech_ms(self) -> int:
        """From the first word to the last one, without the silence around them."""
        if self.words:
            return round((self.words[-1].end - self.words[0].start) * 1000)
        return round(len(self.audio) * 1000 / RATE)


class TurnRecorder:
    """Stores the turns of a session through its service. Audio stays in memory unless asked."""

    def __init__(self, database: Database, session_id: int, audio_dir: Path, save_audio: bool):
        self.session_id = session_id
        self._database = database
        self._audio_dir = audio_dir
        self._save_audio = save_audio
        self._segments: list[Segment] = []
        self._timings: dict[str, Any] | None = None
        self._sentences: list[str] = []
        self._lock = asyncio.Lock()

    def add_segment(self, audio: np.ndarray, words: list[Any]) -> None:
        self._segments.append(Segment(audio, words, utc_now()))

    def set_timings(self, timings: dict[str, Any]) -> None:
        self._timings = timings

    def add_sentence(self, text: str) -> None:
        """A sentence that the tutor starts to say."""
        self._sentences.append(text)

    async def user_turn(self, text: str) -> tuple[int, list[Segment]] | None:
        """Stores what the user said. Returns the id of the turn and its audio, for the analysis."""
        segments, self._segments = self._segments, []
        if not text.strip():
            return None
        started_at = utc_now()
        if segments:
            started_at = segments[0].ended_at - timedelta(seconds=len(segments[0].audio) / RATE)
        path = await asyncio.to_thread(self._write, segments) if self._save_audio and segments else None
        turn_id = await self._add(NewTurn(
            speaker="user", text=text.strip(), started_at=started_at, audio_path=path,
            speech_ms=sum(s.speech_ms for s in segments),
        ))
        return turn_id, segments

    async def tutor_turn(self, text: str, interrupted: bool) -> None:
        timings, self._timings = self._timings, None
        sentences, self._sentences = self._sentences, []
        if not text.strip() and interrupted and sentences:
            text = sentences[0]
        if text.strip():
            await self._add(NewTurn(
                speaker="tutor", text=text.strip(), interrupted=interrupted, timings=timings
            ))

    async def end(self) -> None:
        async with self._lock, self._database.session() as db:
            await SessionsService(db).end(self.session_id)

    async def _add(self, turn: NewTurn) -> int:
        async with self._lock, self._database.session() as db:
            return (await SessionsService(db).add_turn(self.session_id, turn)).id

    def _write(self, segments: list[Segment]) -> str:
        self._audio_dir.mkdir(parents=True, exist_ok=True)
        path = self._audio_dir / f"{self.session_id}-{utc_now():%Y%m%dT%H%M%S%f}.wav"
        audio = np.concatenate([s.audio for s in segments])
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", ""))
            out.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        return str(path)
