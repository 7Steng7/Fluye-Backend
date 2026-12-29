import json
import re
from collections.abc import Awaitable, Callable

import httpx
from pipecat.services.ollama.llm import OLLamaLLMService

from app.modules.corrections.service import INSTRUCTIONS as CORRECTION_INSTRUCTIONS


def text_only_variant(name: str, show: dict, context: int) -> dict:
    """Request that creates a model from the text weights only, without the vision module."""
    modelfile = show["modelfile"]
    weights = re.search(r"^FROM .*sha256[-:]([0-9a-f]+)", modelfile, re.MULTILINE)
    if weights is None:
        raise ValueError("Ollama did not report the weights of the model")
    parameters = {}
    for line in show.get("parameters", "").splitlines():
        key, value = line.split(maxsplit=1)
        if key != "stop":
            parameters[key] = json.loads(value)
    body = {
        "model": name, "files": {"model.gguf": f"sha256:{weights[1]}"}, "template": show["template"],
        "parameters": {**parameters, "num_ctx": context}, "stream": False,
    }
    for field in ("renderer", "parser"):
        if found := re.search(rf"^{field.upper()} (\S+)", modelfile, re.MULTILINE):
            body[field] = found[1]
    return body


async def is_open(url: str) -> bool:
    try:
        async with httpx.AsyncClient(base_url=url, timeout=3) as client:
            return (await client.get("/api/version")).is_success
    except httpx.TransportError:
        return False


async def warm_up(client: httpx.AsyncClient, model: str, instructions: str) -> None:
    """Makes the tutor answer before the first user does.

    Loading the weights is not enough: after a cold start the first answer took over a minute, and
    the first prompt above 512 tokens (the batch size) took nine seconds.
    """
    for text in ("hello " * 800, "Hello!"):
        response = await client.post("/v1/chat/completions", json={
            "model": model, "max_tokens": 8, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": text}],
        })
        response.raise_for_status()


async def prepare_tutor_model(url: str, base: str, context: int, instructions: str) -> str:
    """Creates a text-only variant with a fixed context size and loads it in the GPU.

    The OpenAI-compatible endpoint that Pipecat uses cannot set the context size per request.
    """
    name = "fluye-" + base.replace(":", "-").replace("/", "-")
    async with httpx.AsyncClient(base_url=url, timeout=300) as client:
        show = await client.post("/api/show", json={"model": base})
        show.raise_for_status()
        created = await client.post("/api/create", json=text_only_variant(name, show.json(), context))
        created.raise_for_status()
        loaded = await client.post("/api/generate", json={"model": name, "keep_alive": "1h"})
        loaded.raise_for_status()
        await warm_up(client, name, instructions)
    return name


def tutor_llm(url: str, model: str, instructions: str) -> OLLamaLLMService:
    return OLLamaLLMService(
        base_url=f"{url}/v1",
        settings=OLLamaLLMService.Settings(
            model=model, system_instruction=instructions, temperature=0.6, max_tokens=160,
            extra={"reasoning_effort": "none"},
        ),
    )


def corrector(url: str, model: str) -> Callable[[str], Awaitable[str]]:
    """Asks the model of the tutor for the corrected version of a phrase."""
    schema = {"type": "object", "properties": {"corrected": {"type": "string"}}, "required": ["corrected"]}

    async def correct(text: str) -> str:
        async with httpx.AsyncClient(base_url=url, timeout=60) as client:
            response = await client.post("/api/chat", json={
                "model": model, "stream": False, "think": False, "keep_alive": "1h", "format": schema,
                "messages": [
                    {"role": "system", "content": CORRECTION_INSTRUCTIONS},
                    {"role": "user", "content": json.dumps(text, ensure_ascii=False)},
                ],
                # Temperature 0: the same phrase always gets the same correction.
                "options": {"temperature": 0, "num_predict": 400},
            })
        response.raise_for_status()
        try:
            return json.loads(response.json()["message"]["content"])["corrected"]
        except (json.JSONDecodeError, KeyError):
            return ""  # The answer was cut: that phrase stays without a correction.

    return correct
