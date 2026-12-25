from dataclasses import dataclass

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
from app.adapters.ollama import tutor_llm
from app.adapters.whisper import LocalWhisperSTT
from app.core.config import settings
from app.modules.tutor.service import build_instructions, trim_history
from app.pipeline.latency import turn_timings

GREETING = "Hi! I'm glad you're here. What would you like to talk about today?"


@dataclass
class Models:
    whisper: WhisperModel
    kokoro: Kokoro
    llm_name: str


async def run_bot(connection: SmallWebRTCConnection, models: Models) -> None:
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    context = LLMContext()
    smart_turn = LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=settings.unfinished_turn_secs))
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=smart_turn)]
            ),
        ),
    )
    latency = UserBotLatencyObserver()
    worker = PipelineWorker(
        Pipeline([
            transport.input(),
            LocalWhisperSTT(models.whisper, settings.whisper_model),
            aggregators.user(),
            tutor_llm(settings.ollama_url, models.llm_name, build_instructions(settings.level)),
            LocalKokoroTTS(models.kokoro, settings.tutor_voice),
            transport.output(),
            aggregators.assistant(),
        ]),
        params=PipelineParams(enable_metrics=True),
        observers=[latency],
    )

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        await worker.queue_frame(TTSSpeakFrame(GREETING))

    @latency.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(observer, breakdown):
        timings = turn_timings(breakdown)
        logger.info(f"turn timings: {timings}")
        await worker.queue_frame(RTVIServerMessageFrame(data={"event": "turn-timings", **timings}))

    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        messages = context.get_messages()
        trimmed = trim_history(messages)
        if len(trimmed) < len(messages):
            context.set_messages(trimmed)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.cancel()

    await WorkerRunner(handle_sigint=False).run(worker)
