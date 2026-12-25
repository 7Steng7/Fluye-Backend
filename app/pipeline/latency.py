from typing import Any


def turn_timings(breakdown: Any) -> dict:
    """Turns Pipecat's latency breakdown into milliseconds per stage."""
    stages: dict[str, float] = {}
    for part in breakdown.contributions:
        stages[part.key] = stages.get(part.key, 0) + part.duration_secs * 1000
    return {
        "total_ms": round(breakdown.total_secs * 1000),
        "stages": {key: round(value) for key, value in stages.items()},
    }
