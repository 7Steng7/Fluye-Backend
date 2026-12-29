import pytest

from app.modules.corrections.service import CorrectionsService, choose
from app.modules.sessions.service import NewTurn, SessionsService


@pytest.mark.parametrize(("said", "proposed"), [
    ("I live in Bogota.", "I live in Bogotá"),
    ("yes, i like it", "Yes, I like it."),
    ("I'm fine.", "I’m fine."),
    ("I like it.", ""),
])
def test_writing_details_are_not_mistakes(said, proposed):
    assert choose(said, proposed) is None


def test_a_different_sentence_is_not_a_correction():
    assert choose("I go home yesterday.", "The weather in London is lovely today, my friend.") is None


def test_a_real_correction_is_kept_without_quotes():
    assert choose("I go home yesterday.", ' "I went home yesterday." ') == "I went home yesterday."


async def _session(db, *turns):
    service = SessionsService(db)
    session = await service.start(level="B1", topic=None, llm_model="l", stt_model="s", tts_voice="v")
    for speaker, text in turns:
        await service.add_turn(session.id, NewTurn(speaker=speaker, text=text))
    return session.id


async def test_only_the_phrases_of_the_user_are_corrected(db):
    asked = []

    async def correct(text):
        asked.append(text)
        return text.replace("go", "went")

    session_id = await _session(
        db, ("tutor", "Where did you go?"), ("user", "Yesterday I go home."), ("user", "Yes, sure."),
        ("user", "It was a nice day."),
    )
    await CorrectionsService(db, correct).review(session_id)
    session = await SessionsService(db).get(session_id)
    assert asked == ["Yesterday I go home.", "It was a nice day."]
    assert [t.correction for t in session.turns] == [None, "Yesterday I went home.", None, None]
    assert session.corrected_at is not None


async def test_a_failed_review_is_not_marked_as_done(db):
    async def broken(text):
        raise ConnectionError

    session_id = await _session(db, ("user", "Yesterday I go home."))
    with pytest.raises(ConnectionError):
        await CorrectionsService(db, broken).review(session_id)
    assert (await SessionsService(db).get(session_id)).corrected_at is None
