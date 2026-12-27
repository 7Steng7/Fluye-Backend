import json
import re
from functools import lru_cache
from pathlib import Path

import espeakng_loader
import numpy as np
import onnxruntime as ort
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper
from phonemizer.separator import Separator

from app.modules.pronunciation.scoring import Heard

_FRAME_MS = 20
_BLANK = 0
# On their own espeak gives these words the strong form, which nobody uses inside a sentence.
_WEAK_FORMS = {"a": ["ɐ"], "to": ["t", "ə"], "the": ["ð", "ə"], "of": ["ʌ", "v"], "and": ["æ", "n", "d"]}


class PhonemeRecognizer:
    """Wav2Vec2 trained to write phonemes, on the processor, plus the expected ones from espeak-ng."""

    def __init__(self, models_dir: Path, threads: int = 4):
        folder = models_dir / "phonemes"
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(folder / "model_int8.onnx"), options, providers=["CPUExecutionProvider"]
        )
        vocabulary = json.loads((folder / "vocab.json").read_text("utf-8"))
        self._phones = {index: phone for phone, index in vocabulary.items() if not phone.startswith("<")}
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self._espeak = EspeakBackend("en-us", with_stress=False, language_switch="remove-flags")
        self._separator = Separator(phone=" ", word=" | ")
        self.expected = lru_cache(maxsize=4096)(self._expected)

    def _expected(self, word: str) -> tuple[str, ...]:
        """Phonemes of one word in US English."""
        clean = re.sub(r"[^\w' -]", "", word.replace("’", "'")).strip().lower()
        if not clean:
            return ()
        if clean in _WEAK_FORMS:
            return tuple(_WEAK_FORMS[clean])
        text = self._espeak.phonemize([clean], separator=self._separator, strip=True)[0]
        return tuple(phone for phone in text.split() if phone != "|")

    def heard(self, audio: np.ndarray) -> list[Heard]:
        """Phonemes in 16 kHz audio, with their times and the most likely alternatives."""
        normal = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        logits = self._session.run(None, {"input_values": normal[None].astype(np.float32)})[0][0]
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        best = probs.argmax(-1)
        result, start = [], 0
        for end in range(1, len(best) + 1):
            if end < len(best) and best[end] == best[start]:
                continue
            phone = self._phones.get(int(best[start]))
            if best[start] != _BLANK and phone:
                peak = probs[start:end].max(0)
                top = [i for i in np.argsort(peak)[::-1][:8] if int(i) in self._phones]
                result.append(Heard(
                    phone, start * _FRAME_MS, end * _FRAME_MS, {self._phones[int(i)]: float(peak[i]) for i in top}
                ))
            start = end
        return result
