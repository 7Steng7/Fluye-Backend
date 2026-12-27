import asyncio

from app.pipeline.pronunciation import PronunciationQueue


async def test_results_are_sent_in_order_and_pending_ones_finish_on_close():
    sent = []

    async def work(turn_id, segments):
        await asyncio.sleep(0.01)
        sent.append(turn_id)

    queue = PronunciationQueue(work)
    queue.add(1, ["audio"])
    queue.add(2, ["audio"])
    assert sent == []
    await queue.close()
    assert sent == [1, 2]


async def test_a_failure_does_not_stop_the_next_analysis():
    sent = []

    async def work(turn_id, segments):
        if turn_id == 1:
            raise RuntimeError("model failed")
        sent.append(turn_id)

    queue = PronunciationQueue(work)
    queue.add(1, ["audio"])
    queue.add(2, ["audio"])
    await queue.close()
    assert sent == [2]
