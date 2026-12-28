from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import utc_now
from app.modules.pronunciation.models import PronunciationWord
from app.modules.pronunciation.service import PronunciationService, review_sounds
from app.modules.sessions.models import Session
from app.modules.sessions.service import SessionsService

# With fewer words in one of the halves, one error more or less would look like a trend.
MIN_WORDS_TO_COMPARE = 100
MIN_ERRORS_TO_COMPARE = 5
MAX_WORDS = 5
MAX_SOUNDS = 6
_WEEK = timedelta(weeks=1)


@dataclass
class Week:
    start: date
    number: int
    minutes: int


@dataclass
class WordCount:
    word: str
    count: int


@dataclass
class SoundTrend:
    sound: str
    heard: str
    words: list[str]
    before: float | None
    now: float | None
    trend: Literal["better", "same", "worse"] | None


@dataclass
class Progress:
    practice_ms: int
    sessions: int
    response_ms: int | None
    weeks: list[Week]
    words: list[WordCount]
    sounds: list[SoundTrend]


def _monday(moment: datetime) -> date:
    """Start of the week in the time zone of this computer."""
    day = moment.astimezone().date()
    return day - timedelta(days=day.weekday())


def _trend(before: float | None, now: float | None) -> Literal["better", "same", "worse"] | None:
    if before is None or now is None:
        return None
    if abs(now - before) <= 0.2 * max(now, before):
        return "same"
    return "better" if now < before else "worse"


class ProgressService:
    def __init__(self, db: AsyncSession):
        self._sessions = SessionsService(db)
        self._pronunciation = PronunciationService(db)

    async def read(self, weeks: int | None, now: datetime | None = None) -> Progress:
        """What was practiced in the last weeks, or since the first session when `weeks` is None."""
        now = now or utc_now()
        last = _monday(now)
        sessions = await self._sessions.with_turns()
        if weeks is None:
            first = min((_monday(s.started_at) for s in sessions), default=last)
        else:
            first = last - (weeks - 1) * _WEEK
        sessions = [s for s in sessions if first <= _monday(s.started_at) <= last]
        flagged = await self._pronunciation.flagged({s.id for s in sessions})

        summaries = {s.id: self._sessions.summary(s) for s in sessions}
        time = Counter[date]()
        for session in sessions:
            time[_monday(session.started_at)] += summaries[session.id].duration_ms
        mondays = [first + n * _WEEK for n in range((last - first) // _WEEK + 1)]
        responses = [
            total for s in sessions for total in self._sessions.response_times(s)
        ]
        return Progress(
            practice_ms=sum(time.values()),
            sessions=len(sessions),
            response_ms=round(sum(responses) / len(responses)) if responses else None,
            weeks=[Week(m, m.isocalendar().week, round(time[m] / 60_000)) for m in mondays],
            words=[
                WordCount(word, count)
                for word, count in Counter(w.word.lower() for _, w in flagged).most_common(MAX_WORDS)
            ],
            sounds=self._sounds(sessions, flagged, mondays[len(mondays) // 2]),
        )

    def _sounds(
        self, sessions: list[Session], flagged: list[tuple[int, PronunciationWord]], middle: date
    ) -> list[SoundTrend]:
        recent = {s.id for s in sessions if _monday(s.started_at) >= middle}
        spoken = Counter[bool]()
        for session in sessions:
            spoken[session.id in recent] += self._sessions.summary(session).user_words

        def rate(sound: str, words: Iterable[tuple[int, PronunciationWord]], half: bool) -> float | None:
            if spoken[half] < MIN_WORDS_TO_COMPARE:
                return None
            errors = sum((w.sound_expected or "") == sound for id_, w in words if (id_ in recent) is half)
            return round(100 * errors / spoken[half], 1)

        result = []
        for item in review_sounds([w for _, w in flagged])[:MAX_SOUNDS]:
            before, now = rate(item.sound, flagged, False), rate(item.sound, flagged, True)
            trend = _trend(before, now) if item.count >= MIN_ERRORS_TO_COMPARE else None
            result.append(SoundTrend(item.sound, item.heard, item.words, before, now, trend))
        return result
