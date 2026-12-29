from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from app.modules.pronunciation.schemas import SoundOut, WordOut


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)] | None = None


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    started_at: datetime
    ended_at: datetime | None
    topic: str | None
    level: str


class SessionListItem(SessionOut):
    duration_ms: int
    flagged_words: int


class SessionList(BaseModel):
    total: int
    items: list[SessionListItem]


class TurnOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    index: int
    speaker: Literal["user", "tutor"]
    text: str
    interrupted: bool
    started_at: datetime
    timings: dict[str, Any] | None
    correction: str | None
    words: list[WordOut] = []


class SummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    duration_ms: int
    user_turns: int
    user_words: int
    user_speech_ms: int
    response_ms: int | None
    flagged_words: int = 0
    sounds: list[SoundOut] = []


class SessionDetail(SessionOut):
    corrections_ready: bool
    summary: SummaryOut
    turns: list[TurnOut]


class DeletedAudio(BaseModel):
    deleted: int
