from sqlalchemy import JSON, CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


class UserSettings(Base):
    __tablename__ = "settings"
    __table_args__ = (CheckConstraint("id = 1", name="single_row"),)

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    level: Mapped[str] = mapped_column(default="B1")
    tutor_voice: Mapped[str] = mapped_column(default="af_heart")
    topics: Mapped[list[str]] = mapped_column(JSON, default=list)
    save_audio: Mapped[bool] = mapped_column(default=False)
    flag_threshold: Mapped[int] = mapped_column(default=60)
