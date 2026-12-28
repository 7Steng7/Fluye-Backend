from datetime import UTC, datetime, timedelta

from app.modules.progress.service import ProgressService
from app.modules.pronunciation.models import PronunciationWord
from app.modules.sessions.service import NewTurn, SessionsService

NOW = datetime(2026, 12, 23, 18, tzinfo=UTC)  # Wednesday


async def _practice(db, ago_weeks, words, wrong=(), minutes=10):
    """A session with one phrase, where `wrong` are the flagged words."""
    service = SessionsService(db)
    session = await service.start(level="B1", topic=None, llm_model="l", stt_model="s", tts_voice="v")
    session.started_at = NOW - timedelta(weeks=ago_weeks)
    session.ended_at = session.started_at + timedelta(minutes=minutes)
    turn = await service.add_turn(session.id, NewTurn(speaker="user", text="word " * words))
    db.add_all(
        PronunciationWord(turn_id=turn.id, word=w, start_ms=0, end_ms=1, expected="x", heard="y",
                          sound_expected=e, sound_heard=h, score=40, flagged=True)
        for w, e, h in wrong
    )
    await db.commit()


async def test_minutes_by_week_include_the_empty_weeks(db):
    await _practice(db, 0, 10, minutes=12)
    await _practice(db, 0, 10, minutes=8)
    await _practice(db, 2, 10, minutes=5)
    progress = await ProgressService(db).read(weeks=4, now=NOW)
    assert [w.minutes for w in progress.weeks] == [0, 5, 0, 20]
    assert [w.number for w in progress.weeks] == [49, 50, 51, 52]
    assert (progress.sessions, progress.practice_ms) == (3, 25 * 60_000)


async def test_older_sessions_only_count_when_everything_is_asked(db):
    await _practice(db, 0, 10)
    await _practice(db, 9, 10)
    assert (await ProgressService(db).read(weeks=4, now=NOW)).sessions == 1
    everything = await ProgressService(db).read(weeks=None, now=NOW)
    assert (everything.sessions, len(everything.weeks)) == (2, 10)


async def test_sounds_compare_the_two_halves_of_the_period(db):
    await _practice(db, 3, 200, [("think", "θ", "t")] * 8 + [("very", "v", "b")] * 3)
    await _practice(db, 0, 200, [("Think", "θ", "t")] * 2 + [("very", "v", "b")] * 3)
    progress = await ProgressService(db).read(weeks=4, now=NOW)
    th, v = progress.sounds
    assert (th.sound, th.heard, th.words, th.before, th.now, th.trend) == ("θ", "t", ["think"], 4.0, 1.0, "better")
    assert (v.sound, v.trend) == ("v", "same")
    assert [(w.word, w.count) for w in progress.words] == [("think", 10), ("very", 6)]


async def test_there_is_no_trend_with_little_speech(db):
    await _practice(db, 3, 20, [("think", "θ", "t")])
    await _practice(db, 0, 500, [("think", "θ", "t")])
    assert (await ProgressService(db).read(weeks=4, now=NOW)).sounds[0].trend is None


async def test_a_few_errors_are_not_a_trend(db):
    await _practice(db, 3, 300, [("think", "θ", "t")])
    await _practice(db, 0, 300, [("think", "θ", "t")] * 2)
    assert (await ProgressService(db).read(weeks=4, now=NOW)).sounds[0].trend is None


async def test_nothing_practiced_yet(db):
    progress = await ProgressService(db).read(weeks=None, now=NOW)
    assert (progress.sessions, progress.sounds, progress.response_ms, len(progress.weeks)) == (0, [], None, 1)
