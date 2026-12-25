import asyncio
from collections.abc import Callable


async def keep_warm(work: Callable[[], object], every: float = 0.8) -> None:
    """Runs a tiny job until cancelled, so the GPU keeps its full clock speed.

    Between turns the GPU slows down, and Whisper then takes twice as long.
    """
    while True:
        await asyncio.to_thread(work)
        await asyncio.sleep(every)
