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
    assert (detail["corrections_ready"], detail["turns"][0]["correction"]) == (False, None)
    assert detail["turns"][0]["text"] == "I went home."
    assert detail["started_at"].endswith("Z")
    listed = (await api.get("/api/v1/sessions")).json()
    assert (listed["total"], [s["id"] for s in listed["items"]]) == (1, [session_id])
    assert listed["items"][0]["flagged_words"] == 0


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


async def test_health_tells_which_models_are_missing(api):
    api.app.state.steps = {"tutor": "error"}
    body = (await api.get("/api/v1/health")).json()
    assert (body["status"], body["steps"]) == ("error", {"tutor": "error"})


async def test_progress_starts_empty(api):
    body = (await api.get("/api/v1/progress?weeks=8")).json()
    assert (len(body["weeks"]), body["sessions"]) == (8, 0)
    assert (await api.get("/api/v1/progress?weeks=0")).status_code == 422


async def test_voice_sample_needs_the_models(api):
    assert (await api.get("/api/v1/voices/af_heart/sample")).status_code == 503
    assert (await api.get("/api/v1/voices/nobody/sample")).status_code == 422


async def test_interface_is_served_with_its_routes(api, tmp_path, monkeypatch):
    from app.core.config import settings

    dist = tmp_path / "dist"
    monkeypatch.setattr(settings, "frontend_dir", dist)
    assert "prueba" in (await api.get("/")).text
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<p>interface</p>")
    (dist / "assets" / "app.js").write_text("1")
    (tmp_path / "secret.txt").write_text("secret")
    for path in ("/", "/historial/3"):
        page = await api.get(path)
        assert "interface" in page.text
        assert "default-src 'self'" in page.headers["content-security-policy"]
    script = await api.get("/assets/app.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert "secret" not in (await api.get("/%2e%2e/secret.txt")).text
    assert (await api.get("/api/v1/nothing")).status_code == 404
