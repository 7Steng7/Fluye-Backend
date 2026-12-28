from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.modules.progress.schemas import ProgressOut
from app.modules.progress.service import ProgressService

router = APIRouter(tags=["progress"])


def get_service(db: Annotated[AsyncSession, Depends(get_db)]) -> ProgressService:
    return ProgressService(db)


@router.get("/progress", response_model=ProgressOut)
async def read_progress(
    service: Annotated[ProgressService, Depends(get_service)],
    weeks: Annotated[int | None, Query(ge=1, le=52)] = None,
):
    """Without `weeks`, everything since the first session."""
    return await service.read(weeks)
