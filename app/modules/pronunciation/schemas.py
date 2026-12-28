from pydantic import BaseModel, ConfigDict


class WordOut(BaseModel):
    """Also the content of the `pronunciation` event."""

    model_config = ConfigDict(from_attributes=True)

    word: str
    start_ms: int
    end_ms: int
    expected: str
    heard: str
    sound_expected: str | None
    sound_heard: str | None
    score: int
    flagged: bool


class SoundOut(BaseModel):
    """A sound to practice. An empty side means a sound that was added or lost."""

    model_config = ConfigDict(from_attributes=True)

    sound: str
    heard: str
    count: int
    words: list[str]
