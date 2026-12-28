from collections.abc import Sequence
from pathlib import Path

_PROMPT = Path(__file__).parent / "prompts" / "tutor_v2.md"
VOICE_SAMPLE = "Hi! I'm your English tutor. How was your day?"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def build_instructions(level: str, topic: str | None = None, preferred: Sequence[str] = ()) -> str:
    text = _PROMPT.read_text("utf-8").replace("{level}", level).strip()
    if topic:
        text += f"\n- Today's topic is: {_one_line(topic)}. Stay close to it unless the learner changes it."
    elif preferred:
        text += f"\n- The learner likes to talk about: {', '.join(map(_one_line, preferred))}."
    return text


def greeting(topic: str | None = None) -> str:
    if topic:
        return f"Hi! I'm glad you're here. Let's talk about {_one_line(topic)}. Where should we start?"
    return "Hi! I'm glad you're here. What would you like to talk about today?"


def trim_history(messages: list[dict], limit: int = 24, keep: int = 12) -> list[dict]:
    """Drops old turns in blocks, so Ollama can reuse its prompt cache on most turns."""
    if len(messages) <= limit:
        return messages
    recent = messages[-keep:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return recent
