import wave
from types import SimpleNamespace

import numpy as np

from app.modules.sessions.service import SessionsService
from app.modules.settings.service import SettingsService
from app.pipeline.recorder import TurnRecorder

SECOND = np.full(16000, 0.5, dtype=np.float32)


async def _recorder(database, tmp_path, save_audio=False):
    async with database.session() as db:
        await SettingsService(db).update({"save_audio": save_audio})
        session = await SessionsService(db).start(
            level="B1", topic=None, llm_model="llm", stt_model="stt", tts_voice="v"
        )
    return TurnRecorder(database, session.id, tmp_path / "audio", save_audio=save_audio)


async def _turns(database, recorder):
    async with database.session() as db:
        return (await SessionsService(db).get(recorder.session_id)).turns


async def test_user_turn_joins_its_segments(database, tmp_path):
    recorder = await _recorder(database, tmp_path)
    recorder.add_segment(SECOND, [])
    recorder.add_segment(SECOND, [])
    await recorder.user_turn("I like it.")
    turn = (await _turns(database, recorder))[0]
    assert (turn.speaker, turn.text, turn.speech_ms, turn.audio_path) == ("user", "I like it.", 2000, None)
    assert not (tmp_path / "audio").exists()


async def test_audio_is_saved_only_when_the_user_asks(database, tmp_path):
    recorder = await _recorder(database, tmp_path, save_audio=True)
    recorder.add_segment(SECOND, [])
    await recorder.user_turn("Hi.")
    turn = (await _turns(database, recorder))[0]
    with wave.open(turn.audio_path) as saved:
        assert (saved.getframerate(), saved.getnframes()) == (16000, 16000)


async def test_tutor_turn_keeps_timings_and_interruption(database, tmp_path):
    recorder = await _recorder(database, tmp_path)
    recorder.set_timings({"total_ms": 900})
    await recorder.tutor_turn("Nice! And you?", interrupted=True)
    await recorder.tutor_turn("Go on.", interrupted=False)
    first, second = await _turns(database, recorder)
    assert (first.interrupted, first.timings) == (True, {"total_ms": 900})
    assert (second.interrupted, second.timings) == (False, None)


async def test_empty_turns_are_not_stored(database, tmp_path):
    recorder = await _recorder(database, tmp_path)
    await recorder.user_turn("  ")
    await recorder.tutor_turn("", interrupted=True)
    assert await _turns(database, recorder) == []


async def test_speaking_time_leaves_out_the_silence_around_the_words(database, tmp_path):
    recorder = await _recorder(database, tmp_path)
    words = [SimpleNamespace(start=0.2, end=0.4), SimpleNamespace(start=0.5, end=0.7)]
    recorder.add_segment(SECOND, words)
    await recorder.user_turn("I do.")
    assert (await _turns(database, recorder))[0].speech_ms == 500


async def test_a_tutor_cut_in_its_first_sentence_is_still_stored(database, tmp_path):
    """Pipecat reports no text in that case, but the user heard part of it."""
    recorder = await _recorder(database, tmp_path)
    recorder.add_sentence("Hi! I'm glad you're here.")
    recorder.add_sentence("Not said yet.")
    await recorder.tutor_turn("", interrupted=True)
    recorder.add_sentence("What happened?")
    await recorder.tutor_turn("What happened?", interrupted=False)
    await recorder.tutor_turn("", interrupted=True)
    turns = await _turns(database, recorder)
    assert [(t.text, t.interrupted) for t in turns] == [
        ("Hi! I'm glad you're here.", True), ("What happened?", False)
    ]
