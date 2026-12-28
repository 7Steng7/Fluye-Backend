from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

Trend = Literal["better", "same", "worse"]


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class WeekOut(_Out):
    start: date
    number: int
    minutes: int


class WordCountOut(_Out):
    word: str
    count: int


class SoundTrendOut(_Out):
    """Errors for every 100 spoken words, in each half of the period."""

    sound: str
    heard: str
    words: list[str]
    before: float | None
    now: float | None
    # Empty when too little was said to compare.
    trend: Trend | None


class ProgressOut(_Out):
    practice_ms: int
    sessions: int
    response_ms: int | None
    weeks: list[WeekOut]
    words: list[WordCountOut]
    sounds: list[SoundTrendOut]
