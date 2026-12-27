"""Page to record the pronunciation phrases with your own voice. It stays on this computer.

python benchmarks/record_pronunciation.py    # and open http://localhost:8001
"""

import wave
from pathlib import Path

import uvicorn
from common import BACKEND, ROOT
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse

PHRASES = BACKEND / "tests/evals/pronunciation_phrases.json"
FOLDER = ROOT / "data" / "pronunciation_set"
KINDS = ("good", "error")
MAX_BYTES = 16000 * 2 * 20

app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.get("/")
def page():
    return FileResponse(Path(__file__).parent / "record_pronunciation.html")


@app.get("/phrases")
def phrases():
    return FileResponse(PHRASES, media_type="application/json")


@app.get("/recordings")
def recordings() -> list[str]:
    return sorted(path.stem for path in FOLDER.glob("*.wav"))


@app.put("/recordings/{number}/{kind}")
async def save(number: int, kind: str, request: Request):
    if kind not in KINDS or not 0 <= number < 100:
        raise HTTPException(404)
    pcm = await request.body()
    if not 3200 < len(pcm) <= MAX_BYTES or len(pcm) % 2:
        raise HTTPException(422, "The recording is too short or too long")
    FOLDER.mkdir(parents=True, exist_ok=True)
    with wave.open(str(FOLDER / f"{number:02}-{kind}.wav"), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(pcm)
    return {"saved": True}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="warning")
