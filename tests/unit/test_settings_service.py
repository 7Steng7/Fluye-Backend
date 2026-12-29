from app.modules.settings.models import pause_for
from app.modules.settings.service import SettingsService


async def test_first_read_gives_private_defaults(db):
    settings = await SettingsService(db).get()
    assert (settings.level, settings.save_audio, settings.topics) == ("B1", False, [])


async def test_update_changes_only_what_is_sent(db):
    service = SettingsService(db)
    await service.update({"level": "B2", "topics": ["travel"]})
    updated = await service.update({"save_audio": True})
    assert (updated.level, updated.topics, updated.save_audio) == ("B2", ["travel"], True)


async def test_settings_are_kept_for_the_next_run(database):
    async with database.session() as first:
        await SettingsService(first).update({"tutor_voice": "am_michael"})
    async with database.session() as second:
        assert (await SettingsService(second).get()).tutor_voice == "am_michael"


async def test_the_pause_depends_on_the_level_until_the_user_chooses_one(db):
    service = SettingsService(db)
    pauses = [pause_for(level, (await service.get()).pause_secs) for level in ("A2", "B1", "B2", "C1")]
    assert pauses == sorted(pauses, reverse=True)
    assert len(set(pauses)) == 4
    chosen = await service.update({"pause_secs": 6})
    assert pause_for("C1", chosen.pause_secs) == 6
    automatic = await service.update({"pause_secs": None})
    assert pause_for("B1", automatic.pause_secs) == automatic.auto_pause_secs
