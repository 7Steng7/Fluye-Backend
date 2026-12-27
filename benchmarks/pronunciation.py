"""Accuracy of the pronunciation analysis.

python benchmarks/pronunciation.py collect   # runs the models once and keeps what they heard
python benchmarks/pronunciation.py report    # scores it: instant, for tuning scoring.py
"""

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
from common import BACKEND, DATA, MODELS, ROOT

sys.path.insert(0, str(BACKEND))
from app.modules.pronunciation.scoring import Heard
from app.modules.pronunciation.service import is_judged, score_phrase

PHRASES = json.loads((BACKEND / "tests/evals/pronunciation_phrases.json").read_text("utf-8"))
CACHE = DATA / "pronunciation_heard.json"
RECORDINGS = ROOT / "data" / "pronunciation_set"
VOICES = ("am_michael", "af_bella", "am_fenrir")
WEAK = {"a": "ɐ", "to": "tə", "the": "ðə"}


def plain(word: str) -> str:
    return word.strip(".,?!;:\"").lower()


def resample(audio: np.ndarray, rate: int) -> np.ndarray:
    count = int(len(audio) * 16000 / rate)
    return np.interp(np.arange(count) * rate / 16000, np.arange(len(audio)), audio).astype(np.float32)


def synthetic():
    """The phrases said well and with the typical error, which is written in phonemes."""
    from app.adapters.kokoro import load_kokoro

    tts = load_kokoro(MODELS)
    for voice in VOICES:
        for phrase in PHRASES:
            for wrong in (False, True):
                parts = []
                for word in phrase["text"].split():
                    phones = WEAK.get(plain(word)) or tts.tokenizer.phonemize(plain(word), "en-us").strip()
                    if wrong and plain(word) == plain(phrase["word"]):
                        before = phones
                        old, new = phrase["error"]
                        for mark in ("", "ˈ", "ˌ"):
                            # The stress mark goes before the vowel, so it may split the sounds.
                            if mark + old in phones:
                                phones = phones.replace(mark + old, mark + new, 1)
                                break
                        if phones == before:
                            raise SystemExit(f"cannot write the error of {word}: {phones}")
                    parts.append(phones)
                audio, rate = tts.create(" ".join(parts) + ".", voice=voice, lang="en-us", is_phonemes=True)
                yield {"source": voice, "text": phrase["text"], "sound": phrase["sound"],
                       "wrong": [plain(phrase["word"])] if wrong else []}, resample(audio, rate)


def native():
    import pyarrow.parquet as pq
    import soundfile

    for row in pq.read_table(DATA / "librispeech.parquet").to_pylist():
        audio, _ = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if 2 <= len(audio) / 16000 <= 8:
            yield {"source": "native", "text": row["text"].lower(), "sound": "", "wrong": []}, audio


def recorded():
    """What the user recorded with benchmarks/record_pronunciation.py."""
    import soundfile

    for path in sorted(RECORDINGS.glob("*.wav")):
        number, kind = path.stem.split("-")[:2]
        phrase = PHRASES[int(number)]
        audio, rate = soundfile.read(path, dtype="float32")
        yield {"source": "user", "text": phrase["text"], "sound": phrase["sound"],
               "wrong": [plain(phrase["word"])] if kind == "error" else []}, resample(audio, rate)


def collect(sources) -> None:
    from app.adapters.phonemes import PhonemeRecognizer
    from app.adapters.whisper import load_whisper, transcribe
    from app.core.gpu import load_cuda_libraries

    load_cuda_libraries()
    whisper = load_whisper("large-v3-turbo", MODELS)
    clips = []
    for source in sources:
        for label, audio in source():
            _, words = transcribe(whisper, audio)
            label["whisper"] = [[w.word.strip(), w.probability] for w in words]
            clips.append((label, audio))
    names = {plain(w) for c, _ in clips for w in [*c["text"].split(), *(x[0] for x in c["whisper"])]}
    recognizers = [PhonemeRecognizer(MODELS, threads=3) for _ in range(3)]
    expected = {name: list(recognizers[0].expected(name)) for name in names}

    def listen(item):
        index, (label, audio) = item
        recognizer = recognizers[index % 3]
        label["heard"] = [asdict(h) for h in recognizer.heard(audio)]
        return label

    with ThreadPoolExecutor(3) as pool:
        labels = list(pool.map(listen, enumerate(clips)))
    old = json.loads(CACHE.read_text("utf-8")) if CACHE.exists() else {"clips": [], "expected": {}}
    fresh = {c["source"] for c in labels}
    CACHE.write_text(json.dumps({
        "clips": [c for c in old["clips"] if c["source"] not in fresh] + labels,
        "expected": old["expected"] | expected,
    }, ensure_ascii=False), "utf-8")
    print(len(labels), "clips")


def judge(clip, expected, threshold, use_whisper):
    """Words flagged in a clip, and whether the intended word survived the transcription."""
    words = clip["whisper"] if use_whisper else [[w, 1.0] for w in clip["text"].split()]
    known = [(w, expected[plain(w)], p) for w, p in words if expected.get(plain(w))]
    # Whisper may write a word another way ("3rd"): it is the same one if it sounds the same.
    names = {tuple(expected.get(plain(w), [])): plain(w) for w in clip["text"].split()}
    known = [(names.get(tuple(e), plain(w)), e, p) for w, e, p in known]
    scores = score_phrase([(w, e) for w, e, _ in known], [Heard(**h) for h in clip["heard"]])
    flagged = {
        plain(s.word): s for s, (_, _, p) in zip(scores, known, strict=True)
        if s.score is not None and s.score < threshold and is_judged(s.word, p)
    }
    return flagged, {plain(w) for w, _, _ in known}, len(known)


def report() -> None:
    cache = json.loads(CACHE.read_text("utf-8"))
    clips, expected = cache["clips"], cache["expected"]
    sources = sorted({c["source"] for c in clips})
    for use_whisper in (False, True):
        print(f"\n== {'Whisper transcript (real use)' if use_whisper else 'exact text'}")
        for threshold in (40, 45, 50, 55, 60, 65, 70):
            hits = false = missed = total_wrong = lost = 0
            rates = {s: [0, 0] for s in sources}
            for clip in clips:
                flagged, present, count = judge(clip, expected, threshold, use_whisper)
                wrong = set(clip["wrong"])
                hits += len(wrong & flagged.keys())
                missed += len(wrong - flagged.keys())
                lost += len(wrong - present)
                total_wrong += len(wrong)
                false += len(flagged.keys() - wrong)
                rates[clip["source"]][0] += len(flagged.keys() - wrong)
                rates[clip["source"]][1] += count
            precision = 100 * hits / max(1, hits + false)
            print(f"threshold {threshold}: precision {precision:3.0f}%  recall {100 * hits / max(1, total_wrong):3.0f}%"
                  f"  lost by Whisper {lost}/{total_wrong}  false flags per 100 words: "
                  + ", ".join(f"{s} {100 * f / max(1, n):.1f}" for s, (f, n) in rates.items()))
    if "--detail" in sys.argv:
        sounds: dict[str, list[int]] = {}
        for clip in clips:
            flagged, _, _ = judge(clip, expected, 60, False)
            for word in clip["wrong"]:
                sounds.setdefault(clip["sound"], []).append(word in flagged)
            for word, s in flagged.items():
                if word not in clip["wrong"]:
                    print("false", clip["source"], word, s.score, s.expected, s.heard, s.error)
        print({k: f"{sum(v)}/{len(v)}" for k, v in sounds.items()})


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect([recorded] if "--user" in sys.argv else [synthetic, native])
    else:
        report()
