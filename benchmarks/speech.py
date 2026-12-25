"""Speed of one speech model. Usage: python benchmarks/speech.py whisper <model> | kokoro [provider_option=value ...]"""

import io
import re
import sys
import time

from common import BACKEND, DATA, MODELS, save, summary, vram_mb

sys.path.insert(0, str(BACKEND))
from app.core.gpu import load_cuda_libraries

TUTOR_LINES = [
    "Oh, you went to the mountains!", "What was the best part?", "That sounds like a lot of fun.",
    "How long have you worked there?", "I see, she doesn't like coffee.", "What does she drink instead?",
    "Great, you bought a new computer!", "What are you going to use it for?", "Your brother is taller than you?",
    "Do you play any sports together?", "It is hard to make a decision like that.", "What are your options?",
    "Oh no, you missed the bus!", "Did you arrive late to work?", "Breakfast is a great way to start the day.",
    "What did you prepare for them?", "Tell me more about your city.", "People there sound very friendly.",
    "You have lived there for many years.", "What do you like most about it?",
]


def load_clips() -> list[tuple]:
    """Twenty public clips of 2 to 8 seconds with their reference text."""
    import pyarrow.parquet as pq
    import soundfile

    clips = []
    for row in pq.read_table(DATA / "librispeech.parquet").to_pylist():
        audio, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert rate == 16000
        if 2 <= len(audio) / 16000 <= 8:
            clips.append((audio, row["text"]))
        if len(clips) == 20:
            break
    return clips


def word_errors(reference: str, heard: str) -> tuple[int, int]:
    ref, hyp = (re.sub(r"[^a-z' ]", " ", t.lower()).split() for t in (reference, heard))
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1], len(ref)


def whisper(name: str) -> None:
    from faster_whisper import WhisperModel

    clips, before = load_clips(), vram_mb()
    model = WhisperModel(name, device="cuda", compute_type="int8_float16", download_root=str(MODELS / "whisper"))

    def run(audio) -> str:
        segments, _ = model.transcribe(audio, language="en", beam_size=1, word_timestamps=True)
        return " ".join(s.text for s in segments)

    run(clips[0][0])  # warm-up
    times, errors, words = [], 0, 0
    for audio, reference in clips:
        start = time.perf_counter()
        heard = run(audio)
        times.append((time.perf_counter() - start) * 1000)
        wrong, total = word_errors(reference, heard)
        errors, words = errors + wrong, words + total
    save("whisper-" + name.replace("/", "-"), {
        "model": name, "transcribe_ms": summary(times), "wer_pct": round(100 * errors / words, 1),
        "vram_added_mb": vram_mb() - before,
    })


def kokoro() -> None:
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    before = vram_mb()
    options = dict(pair.split("=") for pair in sys.argv[2:])
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    session = ort.InferenceSession(
        str(MODELS / "kokoro/kokoro-v1.0.onnx"), session_options,
        providers=[("CUDAExecutionProvider", options), "CPUExecutionProvider"],
    )
    tts = Kokoro.from_session(session, str(MODELS / "kokoro/voices-v1.0.bin"))
    for line in TUTOR_LINES[:3]:  # warm-up
        tts.create(line, voice="af_heart", lang="en-us")
    times, rtf = [], []
    for line in TUTOR_LINES:
        start = time.perf_counter()
        samples, rate = tts.create(line, voice="af_heart", lang="en-us")
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)
        rtf.append(100 * elapsed / (len(samples) / rate))
    save("-".join(["kokoro", *options.values()]), {
        "options": options,
        "provider": session.get_providers()[0], "sentence_ms": summary(times), "pct_of_audio_length": summary(rtf),
        "vram_added_mb": vram_mb() - before,
    })


if __name__ == "__main__":
    load_cuda_libraries()
    whisper(sys.argv[2]) if sys.argv[1] == "whisper" else kokoro()
