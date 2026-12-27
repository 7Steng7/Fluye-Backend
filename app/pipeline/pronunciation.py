import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger


class PronunciationQueue:
    """Analyzes turns one by one in the background, so the tutor never waits for the result."""

    def __init__(self, work: Callable[[int, list[Any]], Awaitable[None]]):
        self._work = work
        self._pending: asyncio.Queue[tuple[int, list[Any]] | None] = asyncio.Queue()
        self._task = asyncio.create_task(self._run())

    def add(self, turn_id: int, segments: list[Any]) -> None:
        self._pending.put_nowait((turn_id, segments))

    async def close(self) -> None:
        """Finishes what is pending."""
        self._pending.put_nowait(None)
        await self._task

    async def _run(self) -> None:
        while item := await self._pending.get():
            try:
                await self._work(*item)
            except Exception as error:  # noqa: BLE001 - one failed analysis must not stop the rest
                logger.error(f"pronunciation analysis failed: {type(error).__name__}")
