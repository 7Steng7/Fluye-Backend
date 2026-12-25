"""Speed and tutor evaluation of one Ollama model. Usage: python benchmarks/llm.py qwen3:8b"""

import json
import sys
import time

import httpx
from common import BACKEND, save, summary, vram_mb

sys.path.insert(0, str(BACKEND))
from app.modules.tutor.rules import check_reply, split_sentences
from app.modules.tutor.service import build_instructions

URL = "http://127.0.0.1:11434"
# Six previous turns, as the performance test asks.
HISTORY = [
    ("user", "Hi! I am ready to practice."),
    ("assistant", "Great to hear you! How is your day going?"),
    ("user", "It is good, a little busy with work."),
    ("assistant", "Busy days can be fun too. What are you working on?"),
    ("user", "I am making a web page for a client."),
    ("assistant", "That sounds interesting! What do you like most about it?"),
]


def ask(client: httpx.Client, model: str, messages: list[dict]) -> dict:
    body = {
        "model": model, "messages": messages, "stream": True, "think": False, "keep_alive": "10m",
        "options": {"num_ctx": 2048, "temperature": 0.6, "seed": 7, "num_predict": 160},
    }
    text, first_token, first_sentence, final = "", None, None, {}
    start = time.perf_counter()
    with client.stream("POST", f"{URL}/api/chat", json=body) as response:
        if response.status_code != 200:
            raise RuntimeError(response.read().decode())
        for line in response.iter_lines():
            chunk = json.loads(line)
            text += chunk["message"]["content"]
            now = (time.perf_counter() - start) * 1000
            if text.strip() and first_token is None:
                first_token = now
            if first_sentence is None and (len(split_sentences(text)) > 1 or chunk["done"]):
                first_sentence = now
            if chunk["done"]:
                final = chunk
    return {"text": text.strip(), "first_token": first_token or first_sentence, "first_sentence": first_sentence,
            "tps": final["eval_count"] / (final["eval_duration"] / 1e9)}


def main(model: str) -> None:
    system = build_instructions("B1")
    cases = json.loads((BACKEND / "tests/evals/tutor_cases.json").read_text("utf-8"))
    base = [{"role": "system", "content": system}] + [{"role": r, "content": c} for r, c in HISTORY]
    before = vram_mb()
    replies, passed = [], {"english": 0, "length": 0, "recast": 0, "question": 0}
    with httpx.Client(timeout=180) as client:
        ask(client, model, base + [{"role": "user", "content": "Hello!"}])  # loads the model
        placement = client.get(f"{URL}/api/ps").json()["models"][0]
        for case in cases:
            out = ask(client, model, base + [{"role": "user", "content": case["user"]}])
            checks = check_reply(out["text"], case["fix"])
            for rule, ok in checks.items():
                passed[rule] += ok
            replies.append({"user": case["user"], **out, "checks": checks})
    save("llm-" + model.replace(":", "-"), {
        "model": model,
        "first_token_ms": summary([r["first_token"] for r in replies]),
        "first_sentence_ms": summary([r["first_sentence"] for r in replies]),
        "tokens_per_s": summary([r["tps"] for r in replies]),
        "vram_added_mb": vram_mb() - before,
        "gpu_share": round(placement["size_vram"] / placement["size"], 2),
        "rules_pct": {rule: round(100 * n / len(cases)) for rule, n in passed.items()},
        "all_rules_pct": round(100 * sum(all(r["checks"].values()) for r in replies) / len(cases)),
        "replies": replies,
    })


if __name__ == "__main__":
    main(sys.argv[1])
