from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Level = Literal["A2", "B1", "B2", "C1"]
Voice = Literal["af_heart", "af_bella", "am_michael", "am_fenrir", "bf_emma", "bm_george"]
Topic = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]


class SettingsOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    level: Level
    tutor_voice: Voice
    topics: list[str]
    save_audio: bool
    flag_threshold: int
    pause_secs: float | None
    auto_pause_secs: float


class SettingsUpdate(BaseModel):
    """Only the fields that are sent change. None is only valid for the pause: automatic."""

    model_config = ConfigDict(extra="forbid")

    level: Level = "B1"
    tutor_voice: Voice = "af_heart"
    topics: list[Topic] = Field(default=[], max_length=10)
    save_audio: bool = False
    flag_threshold: int = Field(default=60, ge=0, le=100)
    pause_secs: float | None = Field(default=None, ge=1, le=10)
