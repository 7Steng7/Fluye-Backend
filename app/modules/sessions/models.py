from datetime import datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base, UtcDateTime, utc_now


class Session(Base):
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utc_now, index=True)
    ended_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    # When the written corrections were finished.
    corrected_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    topic: Mapped[str | None]
    level: Mapped[str]
    llm_model: Mapped[str]
    stt_model: Mapped[str]
    tts_voice: Mapped[str]
    turns: Mapped[list["Turn"]] = relationship(order_by="Turn.index", cascade="all, delete-orphan")


class Turn(Base):
    __tablename__ = "turns"
    __table_args__ = (UniqueConstraint("session_id", "index"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    index: Mapped[int]
    speaker: Mapped[str]
    text: Mapped[str]
    interrupted: Mapped[bool] = mapped_column(default=False)
    started_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utc_now)
    speech_ms: Mapped[int | None]
    timings: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    audio_path: Mapped[str | None]
    # The corrected version, only when there was a mistake.
    correction: Mapped[str | None]
