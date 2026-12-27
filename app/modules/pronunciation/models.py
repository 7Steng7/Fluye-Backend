from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


class PronunciationWord(Base):
    __tablename__ = "pronunciation_words"

    id: Mapped[int] = mapped_column(primary_key=True)
    turn_id: Mapped[int] = mapped_column(ForeignKey("turns.id", ondelete="CASCADE"), index=True)
    word: Mapped[str]
    start_ms: Mapped[int]
    end_ms: Mapped[int]
    expected: Mapped[str]
    heard: Mapped[str]
    sound_expected: Mapped[str | None]
    sound_heard: Mapped[str | None]
    score: Mapped[int]
    flagged: Mapped[bool] = mapped_column(index=True)
