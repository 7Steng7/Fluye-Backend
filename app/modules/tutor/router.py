import asyncio

from fastapi import APIRouter, HTTPException, Request, Response

from app.adapters.kokoro import to_wav
from app.modules.settings.schemas import Voice
from app.modules.tutor.service import VOICE_SAMPLE

router = APIRouter(tags=["tutor"])


@router.get("/voices/{voice}/sample", response_class=Response)
async def voice_sample(voice: Voice, request: Request):
    """A short phrase, to choose the voice of the tutor."""
    models = request.app.state.models
    if models is None:
        raise HTTPException(503, "The models are not loaded")
    return Response(await asyncio.to_thread(to_wav, models.kokoro, VOICE_SAMPLE, voice), media_type="audio/wav")
