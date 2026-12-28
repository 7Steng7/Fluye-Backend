from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.pronunciation.models import PronunciationWord
from app.modules.pronunciation.scoring import Heard, WordScore, score_words
from app.modules.sessions.models import Turn

RATE = 16000
# Below this, Whisper is guessing: the word may be another one and comparing makes no sense.
MIN_WORD_PROBABILITY = 0.5


# Everybody reduces these words inside a sentence, so comparing them with the dictionary is unfair.
_SMALL_WORDS = frozenset(
    ["a", "an", "and", "am", "are", "as", "at", "be", "but", "can", "could", "do", "for", "from", "had", "has", "have", "he", "her", "him", "his", "i", "i'm", "if", "in", "is", "it", "its", "it's", "me", "my", "of", "on", "or", "our", "she", "should", "so", "some", "than", "that", "the", "their", "them", "there", "they", "to", "us", "was", "we", "were", "will", "with", "would", "you", "your", "you're"]
)
# Words written the same way with two pronunciations: espeak only gives one without the sentence.
_HOMOGRAPHS: dict[str, tuple[tuple[str, ...], ...]] = {
    "live": (("l", "ɪ", "v"), ("l", "aɪ", "v")),
    "lives": (("l", "ɪ", "v", "z"), ("l", "aɪ", "v", "z")),
    "read": (("ɹ", "iː", "d"), ("ɹ", "ɛ", "d")),
    "lead": (("l", "iː", "d"), ("l", "ɛ", "d")),
    "close": (("k", "l", "oʊ", "z"), ("k", "l", "oʊ", "s")),
    "use": (("j", "uː", "z"), ("j", "uː", "s")),
    "wind": (("w", "ɪ", "n", "d"), ("w", "aɪ", "n", "d")),
    "tear": (("t", "ɛɹ"), ("t", "ɪɹ")),
}


class Recognizer(Protocol):
    def expected(self, word: str) -> Sequence[str]: ...

    def heard(self, audio: np.ndarray) -> list[Heard]: ...


class SpokenSegment(Protocol):
    audio: np.ndarray
    words: list[Any]


@dataclass
class SoundReview:
    sound: str
    heard: str
    count: int
    words: list[str]


@dataclass
class Review:
    flagged_words: int
    # Sounds with the most errors first.
    sounds: list[SoundReview]


def review_sounds(words: Sequence[PronunciationWord], examples: int = 3) -> list[SoundReview]:
    """Groups the errors by the sound that was expected. An added sound has nothing expected."""
    groups: dict[str, list[PronunciationWord]] = {}
    for word in words:
        groups.setdefault(word.sound_expected or "", []).append(word)
    result = [
        SoundReview(
            sound, Counter(w.sound_heard or "" for w in group).most_common(1)[0][0], len(group),
            [word for word, _ in Counter(w.word.lower() for w in group).most_common(examples)],
        )
        for sound, group in groups.items()
    ]
    return sorted(result, key=lambda s: -s.count)


def clean(word: str) -> str:
    return word.strip().strip(".,?!;:\"…").replace("’", "'")


def is_judged(word: str, probability: float) -> bool:
    return probability >= MIN_WORD_PROBABILITY and clean(word).lower() not in _SMALL_WORDS


def score_phrase(words: list[tuple[str, list[str]]], heard: list[Heard]) -> list[WordScore]:
    """Scores the words. One with two pronunciations is compared with the one that was said.

    If none matches, it is compared with the most common one, which is the first of the table.
    """
    words = list(words)
    for index, (word, _) in enumerate(words):
        options = _HOMOGRAPHS.get(clean(word).lower(), ())
        for phones in reversed(options):
            words[index] = (word, list(phones))
            if score_words(words, heard)[index].score == 100:
                break
    return score_words(words, heard)


def analyze(recognizer: Recognizer, segments: Sequence[SpokenSegment]) -> list[WordScore]:
    """Scores the words of a turn. It uses the processor: call it outside the event loop."""
    result: list[WordScore] = []
    offset = 0
    for segment in segments:
        words = [(w.word.strip(), list(recognizer.expected(w.word.strip())), w.probability) for w in segment.words]
        words = [w for w in words if w[1]]
        if words:
            scores = score_phrase([(word, phones) for word, phones, _ in words], recognizer.heard(segment.audio))
            for score, (_, _, probability) in zip(scores, words, strict=True):
                if score.score is None or score.start_ms is None or score.end_ms is None:
                    continue
                if is_judged(score.word, probability):
                    result.append(replace(
                        score, word=clean(score.word),
                        start_ms=score.start_ms + offset, end_ms=score.end_ms + offset,
                    ))
        offset += round(len(segment.audio) * 1000 / RATE)
    return result


class PronunciationService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def save(self, turn_id: int, scores: list[WordScore], threshold: int) -> list[PronunciationWord]:
        words = [
            PronunciationWord(
                turn_id=turn_id, word=s.word, start_ms=s.start_ms, end_ms=s.end_ms,
                expected=s.expected, heard=s.heard, score=s.score,
                sound_expected=s.error[0] if s.error else None, sound_heard=s.error[1] if s.error else None,
                flagged=s.score is not None and s.score < threshold,
            )
            for s in scores
        ]
        self._db.add_all(words)
        await self._db.commit()
        return words

    async def for_session(self, session_id: int) -> dict[int, list[PronunciationWord]]:
        """Words of every turn of a session, by turn id."""
        query = (
            select(PronunciationWord).join(Turn, Turn.id == PronunciationWord.turn_id)
            .where(Turn.session_id == session_id).order_by(PronunciationWord.id)
        )
        result: dict[int, list[PronunciationWord]] = {}
        for word in await self._db.scalars(query):
            result.setdefault(word.turn_id, []).append(word)
        return result

    async def review(self, session_id: int) -> Review:
        """What to practice after a session."""
        words = [w for turn in (await self.for_session(session_id)).values() for w in turn if w.flagged]
        return Review(len(words), review_sounds(words))

    async def flagged(self, session_ids: set[int]) -> list[tuple[int, PronunciationWord]]:
        """Flagged words of some sessions, each with the id of its session."""
        query = (
            select(Turn.session_id, PronunciationWord).join(Turn, Turn.id == PronunciationWord.turn_id)
            .where(Turn.session_id.in_(session_ids), PronunciationWord.flagged).order_by(PronunciationWord.id)
        )
        return [(id_, word) for id_, word in await self._db.execute(query)]
