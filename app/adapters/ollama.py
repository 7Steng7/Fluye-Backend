import json
import re

import httpx
from pipecat.services.ollama.llm import OLLamaLLMService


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


async def prepare_tutor_model(url: str, base: str, context: int) -> str:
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
    return name


def tutor_llm(url: str, model: str, instructions: str) -> OLLamaLLMService:
    return OLLamaLLMService(
        base_url=f"{url}/v1",
        settings=OLLamaLLMService.Settings(
            model=model, system_instruction=instructions, temperature=0.6, max_tokens=160,
            extra={"reasoning_effort": "none"},
        ),
    )
