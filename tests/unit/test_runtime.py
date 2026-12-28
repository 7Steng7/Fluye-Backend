import asyncio
from types import SimpleNamespace

from app.pipeline import runtime


def _app():
    return SimpleNamespace(state=SimpleNamespace(models=None, steps={}))


async def _wait(app, state):
    async with asyncio.timeout(2):
        while state not in app.state.steps.values():
            await asyncio.sleep(0.01)


async def test_the_page_is_served_while_the_models_load(monkeypatch):
    release = asyncio.Event()

    async def load(app):
        with runtime.step(app, "speech_to_text"):
            await release.wait()
        app.state.models = "ready"

    monkeypatch.setattr(runtime, "_load", load)
    app = _app()
    async with runtime.load_models(app):
        await _wait(app, "loading")
        assert (app.state.models, app.state.steps["tutor"]) == (None, "waiting")
        release.set()
        await _wait(app, "ready")


async def test_a_model_that_fails_is_reported_and_does_not_stop_the_backend(monkeypatch):
    async def load(app):
        with runtime.step(app, "tutor"):
            raise RuntimeError("no Ollama")

    monkeypatch.setattr(runtime, "_load", load)
    app = _app()
    async with runtime.load_models(app):
        await _wait(app, "error")
        assert app.state.steps["tutor"] == "error"
        assert app.state.models is None


async def test_waits_until_ollama_is_open():
    answers = iter([False, False, True])
    seen = []
    app = _app()

    async def is_open():
        seen.append(app.state.steps.get("tutor"))
        return next(answers)

    await runtime.wait_for_ollama(app, is_open, every=0)
    assert seen == [None, "error", "error"]
