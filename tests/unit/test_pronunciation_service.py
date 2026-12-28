from types import SimpleNamespace

import numpy as np
import pytest

from app.modules.pronunciation.scoring import Heard
from app.modules.pronunciation.service import PronunciationService, analyze
from app.modules.sessions.service import NewTurn, SessionsService

PHONES = {"Kids": ["aɪ"], "think": ["θ", "ɪ", "ŋ", "k"], "soon.": ["s", "oʊ"], "--": []}


class FakeRecognizer:
    def __init__(self, phones):
        self._phones = phones

    def expected(self, word):
        return tuple(PHONES[word])

    def heard(self, audio):
        return [Heard(p, i * 100, i * 100 + 80, {p: 0.95}) for i, p in enumerate(self._phones.split())]


def _segment(words, seconds=1.0):
    return SimpleNamespace(
        audio=np.zeros(int(16000 * seconds), np.float32),
        words=[SimpleNamespace(word=f" {w}", probability=p) for w, p in words],
    )


SAID = [("Kids", 0.9), ("think", 0.9), ("soon.", 0.9)]


def test_analysis_marks_the_mispronounced_word():
    scores = analyze(FakeRecognizer("aɪ t ɪ ŋ k s oʊ"), [_segment(SAID)])
    assert [s.word for s in scores] == ["Kids", "think", "soon"]
    assert min(scores, key=lambda s: s.score).word == "think"


def test_words_whisper_doubts_are_not_judged():
    doubtful = [("Kids", 0.9), ("think", 0.2), ("soon.", 0.9)]
    scores = analyze(FakeRecognizer("aɪ t ɪ ŋ k s oʊ"), [_segment(doubtful)])
    assert [s.word for s in scores] == ["Kids", "soon"]


def test_times_continue_through_the_segments():
    scores = analyze(FakeRecognizer("aɪ"), [_segment([("Kids", 0.9)], 2.0), _segment([("Kids", 0.9)])])
    assert [s.start_ms for s in scores] == [0, 2000]


def test_segment_without_words_is_ignored():
    assert analyze(FakeRecognizer("aɪ"), [_segment([]), _segment([("--", 0.9)])]) == []


@pytest.fixture
async def turn(db):
    sessions = SessionsService(db)
    session = await sessions.start(level="B1", topic=None, llm_model="l", stt_model="s", tts_voice="v")
    return await sessions.add_turn(session.id, NewTurn(speaker="user", text="I think so."))


async def test_words_are_stored_with_their_wrong_sound(db, turn):
    scores = analyze(FakeRecognizer("aɪ t ɪ ŋ k s oʊ"), [_segment(SAID)])
    words = await PronunciationService(db).save(turn.id, scores, threshold=60)
    assert [w.flagged for w in words] == [False, True, False]
    assert (words[1].sound_expected, words[1].sound_heard) == ("θ", "t")
    stored = await PronunciationService(db).for_session(turn.session_id)
    assert [w.word for w in stored[turn.id]] == ["Kids", "think", "soon"]


async def test_summary_lists_the_words_to_review(db, turn):
    scores = analyze(FakeRecognizer("aɪ t ɪ ŋ k s oʊ"), [_segment(SAID)])
    await PronunciationService(db).save(turn.id, scores, threshold=60)
    review = await PronunciationService(db).review(turn.session_id)
    assert (review.flagged_words, [(s.sound, s.count) for s in review.sounds]) == (1, [("θ", 1)])
    assert (review.sounds[0].heard, review.sounds[0].words) == ("t", ["think"])


def test_small_words_are_not_judged():
    """Natives reduce them too: "has" sounds like "həz"."""
    PHONES["has"] = ["h", "æ", "z"]
    scores = analyze(FakeRecognizer("aɪ h ɐ z"), [_segment([("Kids", 0.9), ("has", 0.9)])])
    assert "has" not in [s.word for s in scores]


def test_words_with_two_pronunciations_accept_both():
    PHONES["live"] = ["l", "aɪ", "v"]
    for said in ("l aɪ v", "l ɪ v"):
        assert analyze(FakeRecognizer(said), [_segment([("live", 0.9)])])[0].score == 100
    wrong = analyze(FakeRecognizer("l iː v"), [_segment([("live", 0.9)])])[0]
    assert (wrong.score < 60, wrong.error) == (True, ("ɪ", "iː"))
