from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Select, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.db import utc_now
from app.core.errors import NotFoundError
from app.modules.pronunciation.models import PronunciationWord
from app.modules.pronunciation.service import PronunciationService, Review
from app.modules.sessions.models import Session, Turn
from app.modules.settings.service import SettingsService


@dataclass
class NewTurn:
    speaker: Literal["user", "tutor"]
    text: str
    interrupted: bool = False
    started_at: datetime = field(default_factory=utc_now)
    speech_ms: int | None = None
    timings: dict[str, Any] | None = None
    audio_path: str | None = None


@dataclass
class Summary:
    duration_ms: int
    user_turns: int
    user_words: int
    user_speech_ms: int
    # Average time the tutor took to answer.
    response_ms: int | None


class SessionsService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def start(
        self, *, level: str, topic: str | None, llm_model: str, stt_model: str, tts_voice: str
    ) -> Session:
        session = Session(
            level=level, topic=topic, llm_model=llm_model, stt_model=stt_model, tts_voice=tts_voice
        )
        self._db.add(session)
        await self._db.commit()
        return session

    async def open(self, *, topic: str | None, llm_model: str, stt_model: str) -> Session:
        """Starts a session with the level and voice that the user chose."""
        settings = await SettingsService(self._db).get()
        return await self.start(
            level=settings.level, topic=topic, llm_model=llm_model, stt_model=stt_model,
            tts_voice=settings.tutor_voice,
        )

    async def recent(
        self, limit: int, offset: int, text: str = "", topics: Sequence[str] = ()
    ) -> list[Session]:
        """Newest first. `text` searches in the topic and in what was said; `topics` adds exact ones."""
        query = self._search(select(Session), text, topics).options(selectinload(Session.turns))
        query = query.order_by(Session.started_at.desc(), Session.id.desc())
        return list(await self._db.scalars(query.limit(limit).offset(offset)))

    async def count(self, text: str = "", topics: Sequence[str] = ()) -> int:
        return await self._db.scalar(self._search(select(func.count(Session.id)), text, topics)) or 0

    @staticmethod
    def _search(query: Select, text: str, topics: Sequence[str]) -> Select:
        if not text.strip():
            return query
        said = select(Turn.session_id).where(Turn.text.icontains(text.strip(), autoescape=True))
        return query.where(or_(
            Session.topic.icontains(text.strip(), autoescape=True), Session.topic.in_(topics), Session.id.in_(said)
        ))

    async def flagged_counts(self, sessions: Sequence[Session]) -> Counter[int]:
        """How many words were flagged in each session."""
        flagged = await PronunciationService(self._db).flagged({s.id for s in sessions})
        return Counter(session_id for session_id, _ in flagged)

    async def with_turns(self) -> list[Session]:
        """Every session, oldest first."""
        query = select(Session).options(selectinload(Session.turns)).order_by(Session.started_at)
        return list(await self._db.scalars(query.execution_options(populate_existing=True)))

    async def get(self, session_id: int) -> Session:
        query = select(Session).where(Session.id == session_id).options(selectinload(Session.turns))
        session = await self._db.scalar(query.execution_options(populate_existing=True))
        if session is None:
            raise NotFoundError(f"Session {session_id} does not exist")
        return session

    async def add_turn(self, session_id: int, new: NewTurn) -> Turn:
        if await self._db.get(Session, session_id) is None:
            raise NotFoundError(f"Session {session_id} does not exist")
        count = await self._db.scalar(select(func.count(Turn.id)).where(Turn.session_id == session_id))
        turn = Turn(session_id=session_id, index=count or 0, **asdict(new))
        self._db.add(turn)
        await self._db.commit()
        return turn

    async def end(self, session_id: int) -> Session:
        session = await self.get(session_id)
        if session.ended_at is None:
            session.ended_at = utc_now()
            await self._db.commit()
        return session

    async def pronunciation(self, session_id: int) -> tuple[dict[int, list[PronunciationWord]], Review]:
        """Analyzed words by turn, and what to practice."""
        service = PronunciationService(self._db)
        return await service.for_session(session_id), await service.review(session_id)

    async def close_abandoned(self) -> None:
        """Ends the sessions that a crash or a power cut left open."""
        query = select(Session).where(Session.ended_at.is_(None)).options(selectinload(Session.turns))
        for session in await self._db.scalars(query):
            session.ended_at = session.turns[-1].started_at if session.turns else session.started_at
        await self._db.commit()

    async def delete_audio(self) -> int:
        """Deletes every recording. The transcripts stay."""
        turns = list(await self._db.scalars(select(Turn).where(Turn.audio_path.is_not(None))))
        for turn in turns:
            Path(turn.audio_path or "").unlink(missing_ok=True)
            turn.audio_path = None
        await self._db.commit()
        return len(turns)

    @staticmethod
    def response_times(session: Session) -> list[int]:
        """Milliseconds the tutor took to answer. The greeting answers nobody.

        The wait for a phrase that sounds unfinished is a choice of the user, not slowness.
        """
        timings = [turn.timings for turn in session.turns if turn.timings]
        return [
            t["total_ms"] - t["stages"].get("turn_detection", 0)
            for t in timings if "transcription" in t.get("stages", {})
        ]

    @classmethod
    def summary(cls, session: Session) -> Summary:
        responses = cls.response_times(session)
        user = [turn for turn in session.turns if turn.speaker == "user"]
        duration = (session.ended_at or utc_now()) - session.started_at
        return Summary(
            duration_ms=round(duration.total_seconds() * 1000),
            user_turns=len(user),
            user_words=sum(len(turn.text.split()) for turn in user),
            user_speech_ms=sum(turn.speech_ms or 0 for turn in user),
            response_ms=round(sum(responses) / len(responses)) if responses else None,
        )
