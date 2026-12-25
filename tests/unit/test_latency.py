from types import SimpleNamespace

from app.pipeline.latency import turn_timings


def test_stages_are_added_up_in_milliseconds():
    parts = [
        SimpleNamespace(key="endpointing_wait", duration_secs=0.2),
        SimpleNamespace(key="llm_inference", duration_secs=0.1),
        SimpleNamespace(key="llm_inference", duration_secs=0.15),
    ]
    breakdown = SimpleNamespace(contributions=parts, total_secs=0.45)
    assert turn_timings(breakdown) == {
        "total_ms": 450,
        "stages": {"endpointing_wait": 200, "llm_inference": 250},
    }
