from pathlib import Path

_PROMPT = Path(__file__).parent / "prompts" / "tutor_v2.md"


def build_instructions(level: str) -> str:
    return _PROMPT.read_text("utf-8").replace("{level}", level).strip()


def trim_history(messages: list[dict], limit: int = 24, keep: int = 12) -> list[dict]:
    """Drops old turns in blocks, so Ollama can reuse its prompt cache on most turns."""
    if len(messages) <= limit:
        return messages
    recent = messages[-keep:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return recent
