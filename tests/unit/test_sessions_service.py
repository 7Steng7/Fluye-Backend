from datetime import UTC, datetime, timedelta

import pytest

from app.core.errors import NotFoundError
from app.modules.sessions.service import NewTurn, SessionsService

MODELS = {"llm_model": "llm", "stt_model": "stt", "tts_voice": "af_heart"}


async def _open(service, **extra):
    return await service.start(level="B1", topic=None, **MODELS, **extra)


async def test_waiting_for_the_user_to_finish_is_not_response_time(db):
    service = SessionsService(db)
    session = await service.start(level="B1", topic=None, llm_model="l", stt_model="s", tts_voice="v")
    stages = {"transcription": 200, "turn_detection": 2800}
    await service.add_turn(session.id, NewTurn(speaker="tutor", text="Hi", timings={"total_ms": 4000, "stages": stages}))
    assert service.summary(await service.get(session.id)).response_ms == 1200


async def test_turns_keep_their_order(db):
    service = SessionsService(db)
    session = await _open(service)
    await service.add_turn(session.id, NewTurn(speaker="tutor", text="Hi!"))
    await service.add_turn(session.id, NewTurn(speaker="user", text="Hello."))
    detail = await service.get(session.id)
    assert [(t.index, t.speaker, t.text) for t in detail.turns] == [(0, "tutor", "Hi!"), (1, "user", "Hello.")]


async def test_summary_counts_only_what_the_user_said(db):
    service = SessionsService(db)
    session = await _open(service)
    await service.add_turn(session.id, NewTurn(speaker="tutor", text="How was your day?", speech_ms=900))
    await service.add_turn(session.id, NewTurn(speaker="user", text="It was good.", speech_ms=1500))
    await service.add_turn(session.id, NewTurn(speaker="user", text="Very good.", speech_ms=700))
    ended = await service.end(session.id)
    assert ended.ended_at is not None
    summary = service.summary(ended)
    assert (summary.user_turns, summary.user_words, summary.user_speech_ms) == (2, 5, 2200)


async def test_ending_twice_keeps_the_first_time(db):
    service = SessionsService(db)
    session = await _open(service)
    first = (await service.end(session.id)).ended_at
    assert (await service.end(session.id)).ended_at == first


async def test_unknown_session_is_reported(db):
    with pytest.raises(NotFoundError):
        await SessionsService(db).get(99)
    with pytest.raises(NotFoundError):
        await SessionsService(db).add_turn(99, NewTurn(speaker="user", text="Hi"))


async def test_list_is_newest_first_and_paged(db):
    service = SessionsService(db)
    ids = [(await _open(service)).id for _ in range(3)]
    assert [s.id for s in await service.recent(limit=2, offset=0)] == [ids[2], ids[1]]
    assert [s.id for s in await service.recent(limit=2, offset=2)] == [ids[0]]


async def test_search_finds_topics_and_what_was_said(db):
    service = SessionsService(db)
    travel = await service.start(level="B1", topic="Travel", **MODELS)
    work = await service.start(level="B1", topic="Work", **MODELS)
    await service.add_turn(work.id, NewTurn(speaker="user", text="My boss is 100% kind."))
    assert [s.id for s in await service.recent(20, 0, text="travel")] == [travel.id]
    assert [s.id for s in await service.recent(20, 0, text="BOSS")] == [work.id]
    assert [s.id for s in await service.recent(20, 0, text="0% k")] == [work.id]
    assert await service.recent(20, 0, text="%_%") == []
    assert [s.id for s in await service.recent(20, 0, text="viajes", topics=["Travel"])] == [travel.id]
    assert (await service.count(), await service.count(text="boss")) == (2, 1)


async def test_average_response_ignores_the_greeting(db):
    service = SessionsService(db)
    session = await _open(service)
    for total, stages in ((300, {"pipeline": 300}), (1000, {"transcription": 200}), (2000, {"transcription": 300})):
        await service.add_turn(session.id, NewTurn(
            speaker="tutor", text="Hi", timings={"total_ms": total, "stages": stages}))
    assert service.summary(await service.get(session.id)).response_ms == 1500


async def test_sessions_left_open_by_a_crash_end_at_their_last_turn(db):
    service = SessionsService(db)
    session, empty = await _open(service), await _open(service)
    last = datetime(2026, 1, 1, 10, 5, tzinfo=UTC)
    session.started_at = last - timedelta(minutes=5)
    await service.add_turn(session.id, NewTurn(speaker="user", text="Bye", started_at=last))
    await service.close_abandoned()
    assert (await service.get(session.id)).ended_at == last
    closed = await service.get(empty.id)
    assert closed.ended_at == closed.started_at


async def test_delete_audio_removes_files_but_keeps_the_text(db, tmp_path):
    service = SessionsService(db)
    session = await _open(service)
    recording = tmp_path / "turn.wav"
    recording.write_bytes(b"RIFF")
    await service.add_turn(session.id, NewTurn(speaker="user", text="Hi", audio_path=str(recording)))
    assert await service.delete_audio() == 1
    assert not recording.exists()
    turn = (await service.get(session.id)).turns[0]
    assert (turn.text, turn.audio_path) == ("Hi", None)
