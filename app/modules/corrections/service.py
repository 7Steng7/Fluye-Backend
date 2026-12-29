import unicodedata
from collections.abc import Awaitable, Callable
from difflib import SequenceMatcher
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import utc_now
from app.modules.sessions.service import SessionsService

INSTRUCTIONS = (Path(__file__).parent / "prompt.md").read_text("utf-8").strip()
# "Yes, sure." has nothing to correct.
MIN_WORDS = 3
# Below this, the model wrote another sentence instead of correcting it.
MIN_SIMILARITY = 0.4

Correct = Callable[[str], Awaitable[str]]


def _words(text: str) -> list[str]:
    """Words as they sound: without capital letters, accents or punctuation."""
    text = unicodedata.normalize("NFD", text.lower().replace("’", "'"))
    return "".join(c for c in text if c.isalnum() or c in " '").split()


def choose(said: str, proposed: str) -> str | None:
    """The proposed correction, or None when it changes nothing that can be heard."""
    proposed = proposed.strip().strip('"“”').strip()
    before, after = _words(said), _words(proposed)
    if not after or before == after:
        return None
    if SequenceMatcher(None, before, after, autojunk=False).ratio() < MIN_SIMILARITY:
        return None
    return proposed


class CorrectionsService:
    """Writes the corrected version of what the user said, once the conversation is over."""

    def __init__(self, db: AsyncSession, correct: Correct):
        self._db = db
        self._correct = correct

    async def review(self, session_id: int) -> None:
        session = await SessionsService(self._db).get(session_id)
        for turn in session.turns:
            if turn.speaker == "user" and len(_words(turn.text)) >= MIN_WORDS:
                turn.correction = choose(turn.text, await self._correct(turn.text))
                await self._db.commit()
        session.corrected_at = utc_now()
        await self._db.commit()
