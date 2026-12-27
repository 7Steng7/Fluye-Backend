import json

import httpx
import pytest

from app.adapters.ollama import warm_up


async def test_tutor_answers_a_long_and_a_short_prompt_before_it_is_ready():
    sent = []

    def reply(request):
        sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(reply)) as client:
        await warm_up(client, "tutor", "Be kind.")

    assert [path for path, _ in sent] == ["/v1/chat/completions"] * 2
    long, short = (body["messages"] for _, body in sent)
    # More words than the 512 tokens Ollama processes at once: that path is slow the first time.
    assert len(long[-1]["content"].split()) > 512
    # The last prompt starts like a real session, so its instructions stay cached.
    assert short[0] == {"role": "system", "content": "Be kind."}


async def test_startup_fails_if_the_tutor_cannot_answer():
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    async with httpx.AsyncClient(base_url="http://ollama", transport=transport) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await warm_up(client, "tutor", "Be kind.")
