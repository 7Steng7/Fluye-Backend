from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.settings.models import UserSettings


class SettingsService:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def get(self) -> UserSettings:
        settings = await self._db.get(UserSettings, 1)
        if settings is None:
            settings = UserSettings(id=1)
            self._db.add(settings)
            await self._db.commit()
        return settings

    async def update(self, changes: dict[str, Any]) -> UserSettings:
        settings = await self.get()
        for field, value in changes.items():
            setattr(settings, field, value)
        await self._db.commit()
        return settings
