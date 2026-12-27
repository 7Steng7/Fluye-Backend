from contextlib import asynccontextmanager

import httpx
import pytest

from app.main import create_app
from app.modules.sessions.service import NewTurn, SessionsService


@pytest.fixture
async def api(tmp_path):
    @asynccontextmanager
    async def no_models(app):
        yield

    app = create_app(data_dir=tmp_path, models_lifespan=no_models)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://localhost") as client,
    ):
        client.app = app
        yield client


async def test_session_from_start_to_summary(api):
    created = await api.post("/api/v1/sessions", json={"topic": "travel"})
    assert created.status_code == 201
    session_id = created.json()["id"]
    async with api.app.state.database.session() as db:
        await SessionsService(db).add_turn(session_id, NewTurn(speaker="user", text="I went home."))
    ended = await api.post(f"/api/v1/sessions/{session_id}/end")
    assert ended.json()["summary"]["user_words"] == 3
    detail = (await api.get(f"/api/v1/sessions/{session_id}")).json()
    assert detail["topic"] == "travel"
    assert detail["turns"][0]["text"] == "I went home."
    assert detail["started_at"].endswith("Z")
    assert [s["id"] for s in (await api.get("/api/v1/sessions")).json()] == [session_id]


async def test_errors_follow_rfc_9457(api):
    missing = await api.get("/api/v1/sessions/99")
    assert missing.status_code == 404
    assert missing.headers["content-type"] == "application/problem+json"
    assert set(missing.json()) == {"type", "title", "status", "detail", "instance"}
    invalid = await api.put("/api/v1/settings", json={"level": "Z9"})
    assert (invalid.status_code, invalid.headers["content-type"]) == (422, "application/problem+json")
    unknown = await api.get("/api/v1/nothing")
    assert unknown.headers["content-type"] == "application/problem+json"


async def test_settings_are_read_and_updated(api):
    assert (await api.get("/api/v1/settings")).json()["save_audio"] is False
    updated = await api.put("/api/v1/settings", json={"level": "B2", "topics": ["work"]})
    assert (updated.json()["level"], updated.json()["topics"]) == ("B2", ["work"])


@pytest.mark.parametrize(
    "body", [{"tutor_voice": "xx_nobody"}, {"flag_threshold": 101}, {"level": None}, {"other": 1}]
)
async def test_invalid_settings_are_rejected(api, body):
    assert (await api.put("/api/v1/settings", json=body)).status_code == 422


async def test_other_hosts_are_rejected(api):
    assert (await api.get("/api/v1/settings", headers={"host": "evil.example"})).status_code == 400


async def test_audio_can_be_deleted(api):
    assert (await api.delete("/api/v1/audio")).json() == {"deleted": 0}
