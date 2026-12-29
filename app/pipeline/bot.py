import asyncio
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from loguru import logger
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.adapters.kokoro import LocalKokoroTTS
from app.adapters.ollama import corrector, tutor_llm
from app.adapters.phonemes import PhonemeRecognizer
from app.adapters.whisper import LocalWhisperSTT
from app.core.config import settings
from app.core.db import Database
from app.modules.corrections.service import CorrectionsService
from app.modules.pronunciation.schemas import WordOut
from app.modules.pronunciation.service import PronunciationService, analyze
from app.modules.sessions.models import Session
from app.modules.settings.models import pause_for
from app.modules.settings.service import SettingsService
from app.modules.tutor.service import build_instructions, greeting, trim_history
from app.pipeline.latency import turn_timings
from app.pipeline.pronunciation import PronunciationQueue
from app.pipeline.recorder import TurnRecorder


@dataclass
class Models:
    whisper: WhisperModel
    kokoro: Kokoro
    phonemes: PhonemeRecognizer
    llm_name: str


async def run_bot(
    connection: SmallWebRTCConnection, models: Models, database: Database, session: Session, audio_dir: Path
) -> None:
    async with database.session() as db:
        user = await SettingsService(db).get()
    recorder = TurnRecorder(database, session.id, audio_dir, save_audio=user.save_audio)
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    context = LLMContext()
    # Only for phrases that sound unfinished. The others are answered at once.
    pause = pause_for(session.level, user.pause_secs)
    smart_turn = LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=pause))
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=smart_turn)]
            ),
            # The safety net of Pipecat ends any turn after 5 s of silence, even inside a longer pause.
            user_turn_stop_timeout=pause + 4,
        ),
    )
    latency = UserBotLatencyObserver()

    async def on_sentence(text: str) -> None:
        # Pipecat only tells what was said after each sentence ends.
        recorder.add_sentence(text)
        await worker.queue_frame(RTVIServerMessageFrame(data={"event": "tutor-text", "text": text}))

    worker = PipelineWorker(
        Pipeline([
            transport.input(),
            LocalWhisperSTT(models.whisper, settings.whisper_model, on_segment=recorder.add_segment),
            aggregators.user(),
            tutor_llm(
                settings.ollama_url, models.llm_name,
                build_instructions(session.level, session.topic, user.topics),
            ),
            LocalKokoroTTS(models.kokoro, session.tts_voice, on_sentence=on_sentence),
            transport.output(),
            aggregators.assistant(),
        ]),
        params=PipelineParams(enable_metrics=True),
        observers=[latency],
    )

    async def analyze_turn(turn_id, segments):
        scores = await asyncio.to_thread(analyze, models.phonemes, segments)
        async with database.session() as db:
            threshold = (await SettingsService(db).get()).flag_threshold
            words = await PronunciationService(db).save(turn_id, scores, threshold)
        await worker.queue_frame(RTVIServerMessageFrame(data={
            "event": "pronunciation", "turn_id": turn_id,
            "words": [WordOut.model_validate(word).model_dump() for word in words],
        }))

    pronunciation = PronunciationQueue(analyze_turn)

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        await worker.queue_frame(TTSSpeakFrame(greeting(session.topic)))

    @latency.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(observer, breakdown):
        timings = turn_timings(breakdown)
        logger.info(f"turn timings: {timings}")
        recorder.set_timings(timings)
        await worker.queue_frame(RTVIServerMessageFrame(data={"event": "turn-timings", **timings}))

    @aggregators.user().event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        if turn := await recorder.user_turn(message.content or ""):
            # Joins the segments that were shown one by one, and gives the id that `pronunciation` uses.
            await worker.queue_frame(RTVIServerMessageFrame(data={
                "event": "user-turn", "turn_id": turn[0], "text": (message.content or "").strip(),
            }))
            pronunciation.add(*turn)

    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        await recorder.tutor_turn(message.content, message.interrupted)
        messages = context.get_messages()
        trimmed = trim_history(messages)
        if len(trimmed) < len(messages):
            context.set_messages(trimmed)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.cancel()

    try:
        await WorkerRunner(handle_sigint=False).run(worker)
    finally:
        await recorder.end()
        await pronunciation.close()
        # After the conversation, so it never slows the tutor down.
        try:
            async with database.session() as db:
                await CorrectionsService(db, corrector(settings.ollama_url, models.llm_name)).review(session.id)
        except Exception as error:  # noqa: BLE001 - the session is already stored without them
            logger.error(f"the corrections failed: {type(error).__name__}")
