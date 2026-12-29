from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.db import get_db
from app.modules.pronunciation.schemas import SoundOut, WordOut
from app.modules.sessions.models import Session
from app.modules.sessions.schemas import (
    DeletedAudio,
    SessionCreate,
    SessionDetail,
    SessionList,
    SessionListItem,
    SessionOut,
    SummaryOut,
    TurnOut,
)
from app.modules.sessions.service import SessionsService

router = APIRouter(tags=["sessions"])


def get_service(db: Annotated[AsyncSession, Depends(get_db)]) -> SessionsService:
    return SessionsService(db)


Service = Annotated[SessionsService, Depends(get_service)]


async def _detail(service: SessionsService, session: Session) -> SessionDetail:
    words, review = await service.pronunciation(session.id)
    summary = SummaryOut.model_validate(service.summary(session))
    summary.flagged_words = review.flagged_words
    summary.sounds = [SoundOut.model_validate(sound) for sound in review.sounds]
    turns = [TurnOut.model_validate(turn) for turn in session.turns]
    for turn in turns:
        turn.words = [WordOut.model_validate(word) for word in words.get(turn.id, [])]
    return SessionDetail(
        **SessionOut.model_validate(session).model_dump(), summary=summary, turns=turns,
        corrections_ready=session.corrected_at is not None,
    )


@router.post("/sessions", response_model=SessionOut, status_code=201)
async def start_session(body: SessionCreate, service: Service):
    return await service.open(topic=body.topic, llm_model=settings.llm_model, stt_model=settings.whisper_model)


@router.post("/sessions/{session_id}/end", response_model=SessionDetail)
async def end_session(session_id: int, service: Service):
    return await _detail(service, await service.end(session_id))


@router.get("/sessions", response_model=SessionList)
async def list_sessions(
    service: Service,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    q: Annotated[str, Query(max_length=100)] = "",
    topic: Annotated[list[str], Query()] = [],  # noqa: B006 - FastAPI copies it
):
    sessions = await service.recent(limit, offset, q, topic)
    flagged = await service.flagged_counts(sessions)
    return SessionList(total=await service.count(q, topic), items=[
        SessionListItem(
            **SessionOut.model_validate(s).model_dump(),
            duration_ms=service.summary(s).duration_ms, flagged_words=flagged[s.id],
        )
        for s in sessions
    ])


@router.get("/sessions/{session_id}", response_model=SessionDetail)
async def read_session(session_id: int, service: Service):
    return await _detail(service, await service.get(session_id))


@router.delete("/audio", response_model=DeletedAudio)
async def delete_audio(service: Service):
    return DeletedAudio(deleted=await service.delete_audio())
