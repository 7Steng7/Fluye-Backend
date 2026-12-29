"""Talks to the running backend over WebRTC and measures full turns.

Usage: python benchmarks/conversation.py <turns> [--interrupt] [--think <seconds>]

--think cuts every phrase in half with a silence, as someone who looks for a word.
"""

import asyncio
import json
import sys
import time
import wave
from fractions import Fraction

import httpx
import numpy as np
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame
from common import BACKEND, DATA, MODELS, save, summary, vram_mb

URL = "http://127.0.0.1:8000"
RATE, CHUNK = 24000, 480  # 20 ms
LOUD = 500


def user_clips(count: int) -> list[np.ndarray]:
    """The phrases of the tutor evaluation, spoken by a voice the tutor does not use."""
    cases = json.loads((BACKEND / "tests/evals/tutor_cases.json").read_text("utf-8"))
    folder, tts, clips = DATA / "user_clips", None, []
    folder.mkdir(exist_ok=True)
    for index, case in enumerate(cases[:count]):
        path = folder / f"{index:02}.wav"
        if not path.exists():
            if tts is None:
                from kokoro_onnx import Kokoro

                tts = Kokoro(str(MODELS / "kokoro/kokoro-v1.0.onnx"), str(MODELS / "kokoro/voices-v1.0.bin"))
            samples, _ = tts.create(case["user"], voice="am_michael", lang="en-us")
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, RATE, 0, "NONE", ""))
                out.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
        with wave.open(str(path), "rb") as source:
            audio = np.frombuffer(source.readframes(source.getnframes()), np.int16)
        clips.append(audio[: np.flatnonzero(np.abs(audio) > LOUD)[-1] + 1])
    return clips


def thinking(clip: np.ndarray, seconds: float) -> np.ndarray:
    """The clip with a silence in its quietest moment near the middle."""
    middle, block = len(clip) // 2, RATE // 50
    starts = range(middle - middle // 3, middle + middle // 3, block)
    cut = min(starts, key=lambda at: np.abs(clip[at:at + block]).mean()) + block // 2
    return np.concatenate([clip[:cut], np.zeros(int(seconds * RATE), np.int16), clip[cut:]])


class Microphone(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self.pending = np.zeros(0, np.int16)
        self.position, self.start, self.speech_end = 0, None, None

    def say(self, clip: np.ndarray) -> None:
        self.pending, self.speech_end = clip, None

    async def recv(self) -> AudioFrame:
        self.start = self.start or time.perf_counter()
        await asyncio.sleep(max(0, self.start + self.position / RATE - time.perf_counter()))
        data, had_speech = self.pending[:CHUNK], len(self.pending) > 0
        self.pending = self.pending[CHUNK:]
        if had_speech and len(self.pending) == 0:
            self.speech_end = time.perf_counter()
        frame = AudioFrame.from_ndarray(np.pad(data, (0, CHUNK - len(data)))[None], "s16", "mono")
        frame.sample_rate, frame.pts, frame.time_base = RATE, self.position, Fraction(1, RATE)
        self.position += CHUNK
        return frame


class Client:
    def __init__(self):
        self.pc, self.mic, self.timings, self.seen = RTCPeerConnection(), Microphone(), [], []
        self.speaking, self.last_loud, self.first_loud = False, 0.0, None
        self.tasks, self.words = [], []

    async def connect(self) -> None:
        channel = self.pc.createDataChannel("chat", ordered=True)
        ready = {"label": "rtvi-ai", "type": "client-ready", "id": "1",
                 "data": {"version": "2.0.0", "about": {"library": "fluye-benchmark"}}}
        channel.on("open", lambda: channel.send(json.dumps(ready)))
        channel.on("message", self.on_message)
        self.pc.on("track", lambda track: self.tasks.append(asyncio.ensure_future(self.listen(track))))
        self.pc.addTrack(self.mic)
        await self.pc.setLocalDescription(await self.pc.createOffer())
        async with httpx.AsyncClient(timeout=60) as http:
            local = self.pc.localDescription
            answer = await http.post(f"{URL}/api/v1/rtc/offer", json={"sdp": local.sdp, "type": local.type})
            answer.raise_for_status()
        await self.pc.setRemoteDescription(RTCSessionDescription(answer.json()["sdp"], answer.json()["type"]))

    def on_message(self, raw: str) -> None:
        message = json.loads(raw)
        kind = message.get("type")
        self.seen.append(kind)
        if kind == "bot-started-speaking":
            self.speaking = True
        elif kind == "bot-stopped-speaking":
            self.speaking = False
        elif kind == "server-message" and message["data"].get("event") == "turn-timings" \
                and "transcription" in message["data"]["stages"]:
            self.timings.append(message["data"])
        elif kind == "server-message" and message["data"].get("event") == "pronunciation":
            self.words.append(message["data"]["words"])

    async def listen(self, track) -> None:
        while True:
            frame = await track.recv()
            if np.abs(frame.to_ndarray()).max() > LOUD:
                self.last_loud = time.perf_counter()
                if self.first_loud is None and self.mic.speech_end:
                    self.first_loud = self.last_loud

    async def until(self, condition, seconds: float) -> bool:
        limit = time.perf_counter() + seconds
        while not condition():
            if time.perf_counter() > limit:
                return False
            await asyncio.sleep(0.01)
        return True

    async def quiet(self) -> None:
        await self.until(lambda: not self.speaking and time.perf_counter() - self.last_loud > 0.7, 30)


async def main(turns: int, interrupt: bool, think: float) -> None:
    clips, client = user_clips(30), Client()
    if think:
        clips = [thinking(clip, think) for clip in clips]
    await client.connect()
    if not await client.until(lambda: client.speaking, 20):
        raise SystemExit(f"the tutor never greeted; events: {set(client.seen)}")
    heard, lost, peak, stop_ms, started = [], 0, vram_mb(), None, time.perf_counter()
    await client.quiet()
    for turn in range(turns):
        client.first_loud = None
        client.mic.say(clips[turn % len(clips)])
        if not await client.until(lambda: client.first_loud is not None, 15):
            lost += 1
            continue
        heard.append((client.first_loud - client.mic.speech_end) * 1000)
        peak = max(peak, vram_mb())
        if interrupt and turn == turns - 1:
            await asyncio.sleep(0.5)
            began = time.perf_counter()
            client.mic.say(clips[(turn + 1) % len(clips)])
            await client.until(lambda: time.perf_counter() - client.last_loud > 0.4, 10)
            stop_ms = round((client.last_loud - began) * 1000)
        await client.quiet()
    await client.until(lambda: len(client.words) >= turns - lost, 5)
    stages: dict[str, list] = {}
    for timing in client.timings:
        for key, value in timing["stages"].items():
            stages.setdefault(key, []).append(value)
    save(f"conversation-{turns}", {
        "turns": turns, "lost": lost, "minutes": round((time.perf_counter() - started) / 60, 1),
        "heard_by_client_ms": summary(heard), "reported_ms": summary([t["total_ms"] for t in client.timings]),
        "stages_ms": {key: summary(values) for key, values in stages.items()},
        "pronunciation_events": len(client.words), "words_judged": sum(map(len, client.words)),
        "vram_peak_mb": peak, "audio_stopped_after_interruption_ms": stop_ms,
        "heard_all_ms": [round(v) for v in heard],
    })
    for task in client.tasks:
        task.cancel()
    await client.pc.close()


if __name__ == "__main__":
    pause = float(sys.argv[sys.argv.index("--think") + 1]) if "--think" in sys.argv else 0
    asyncio.run(main(int(sys.argv[1]), "--interrupt" in sys.argv, pause))
