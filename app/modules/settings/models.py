from sqlalchemy import JSON, CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base

# Longest silence accepted when the phrase sounds unfinished. Lower levels need more time to find a word.
_PAUSE_BY_LEVEL = {"A2": 5.0, "B1": 4.0, "B2": 2.5, "C1": 1.5}


def pause_for(level: str, chosen: float | None) -> float:
    return _PAUSE_BY_LEVEL[level] if chosen is None else chosen


class UserSettings(Base):
    __tablename__ = "settings"
    __table_args__ = (CheckConstraint("id = 1", name="single_row"),)

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    level: Mapped[str] = mapped_column(default="B1")
    tutor_voice: Mapped[str] = mapped_column(default="af_heart")
    topics: Mapped[list[str]] = mapped_column(JSON, default=list)
    save_audio: Mapped[bool] = mapped_column(default=False)
    flag_threshold: Mapped[int] = mapped_column(default=60)
    # None: it depends on the level.
    pause_secs: Mapped[float | None]

    @property
    def auto_pause_secs(self) -> float:
        return pause_for(self.level, None)
