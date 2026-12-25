"""Checks that a tutor reply follows the rules of ADR 0013."""

import re

_SENTENCE_END = re.compile(r"(?<!\bMr\.)(?<!\bDr\.)(?<!\bMrs\.)(?<=[.!?])[\"')]*\s+")
_SPANISH = re.compile(
    r"[¿¡]|\b(el|la|los|las|una|que|qué|muy|pero|porque|cómo|está|estoy|usted|tú|con|para|gracias|hola|bien)\b",
    re.IGNORECASE,
)
# Words shared with Spanish that appear in names, so one alone proves nothing.
_MIN_SPANISH_HITS = 2


def split_sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(text.strip()) if part]


def check_reply(reply: str, fix_pattern: str) -> dict[str, bool]:
    text = reply.strip().replace("’", "'")
    return {
        "english": len(_SPANISH.findall(text)) < _MIN_SPANISH_HITS,
        "length": 1 <= len(split_sentences(text)) <= 3,
        "recast": re.search(fix_pattern, text, re.IGNORECASE) is not None,
        "question": text.rstrip("\"')").endswith("?"),
    }
