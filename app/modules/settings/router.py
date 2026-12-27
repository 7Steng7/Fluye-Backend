from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.modules.settings.schemas import SettingsOut, SettingsUpdate
from app.modules.settings.service import SettingsService

router = APIRouter(prefix="/settings", tags=["settings"])


def get_service(db: Annotated[AsyncSession, Depends(get_db)]) -> SettingsService:
    return SettingsService(db)


Service = Annotated[SettingsService, Depends(get_service)]


@router.get("", response_model=SettingsOut)
async def read_settings(service: Service):
    return await service.get()


@router.put("", response_model=SettingsOut)
async def update_settings(body: SettingsUpdate, service: Service):
    return await service.update(body.model_dump(exclude_unset=True))
