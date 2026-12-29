"""How well the written corrections work, with Ollama open. Usage: python benchmarks/corrections.py"""

import asyncio
import json
import re
import sys
import time

from common import BACKEND, save, summary

sys.path.insert(0, str(BACKEND))
from app.adapters.ollama import corrector
from app.modules.corrections.service import choose


async def main(model: str) -> None:
    correct, times = corrector("http://127.0.0.1:11434", model), []
    evals = BACKEND / "tests/evals"

    async def ask(text: str) -> str | None:
        start = time.perf_counter()
        proposed = await correct(text)
        times.append((time.perf_counter() - start) * 1000)
        return choose(text, proposed)

    await ask("Hello there, my friend.")
    wrong = [(c["user"], c["fix"], await ask(c["user"])) for c in json.loads((evals / "tutor_cases.json").read_text("utf-8"))]
    right = [(t, await ask(t)) for t in json.loads((evals / "correct_phrases.json").read_text("utf-8"))]
    # The pattern was written for the tutor, who says "you" instead of "I".
    missed = [(said, new) for said, fix, new in wrong if not new or not re.search(fix.replace("you", "(you|I|me)"), new, re.IGNORECASE)]
    save("corrections", {
        "model": model, "ms": summary(times),
        "mistakes_changed": f"{sum(new is not None for *_, new in wrong)}/{len(wrong)}",
        "correct_phrases_kept": f"{sum(new is None for _, new in right)}/{len(right)}",
        "to_check_by_hand": missed, "wrongly_changed": [r for r in right if r[1]],
    })


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "fluye-qwen3.5-4b"))
