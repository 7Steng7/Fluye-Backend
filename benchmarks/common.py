import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
DATA = ROOT / "data" / "benchmark"
MODELS = ROOT / "models"
DATA.mkdir(parents=True, exist_ok=True)


def summary(values: list[float]) -> dict:
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))]
    return {"median": round(statistics.median(ordered)), "p90": round(p90), "n": len(ordered)}


def vram_mb() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return int(out.split()[0])


def save(name: str, result: dict) -> None:
    (DATA / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "replies"}, ensure_ascii=False))
