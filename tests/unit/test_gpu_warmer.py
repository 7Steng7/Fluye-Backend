import asyncio

from app.pipeline.warmer import keep_warm


async def test_works_at_once_and_repeats_until_cancelled():
    calls = []
    task = asyncio.create_task(keep_warm(lambda: calls.append(1), every=0.01))
    await asyncio.sleep(0.1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    done = len(calls)
    assert done >= 2
    await asyncio.sleep(0.05)
    assert len(calls) == done
