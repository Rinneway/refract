import asyncio
import json

import pytest

from refract.agent.progress import ProgressTracker
from refract.api_jobs import Job


def test_live_subscribers_receive_the_same_events() -> None:
    job = Job(ProgressTracker("event", "profile"))

    async def collect():
        return [frame async for frame in job.stream(0)]

    def publish():
        job({"status": "started", "name": "plan", "label": "Plan"})
        job({"status": "finished", "ok": True, "insight_id": "ins1"})
        job.close("ins1")
        job.close(None)  # finalisation is idempotent

    async def run():
        first = asyncio.create_task(collect())
        second = asyncio.create_task(collect())
        await asyncio.sleep(0)
        await asyncio.to_thread(publish)
        return await asyncio.wait_for(asyncio.gather(first, second), timeout=3)

    first, second = asyncio.run(run())
    assert first == second and len(first) == 3
    assert first[-1].startswith("id: 3\nevent: closed\n")
    assert job.at_end(3) and not job.at_end(2)
    with pytest.raises(ValueError):
        job.at_end(4)
    assert job.tracker.snapshot().insight_id == "ins1"


def test_job_waits_for_storage_and_handles_early_failure() -> None:
    job = Job(ProgressTracker("event", "profile"))
    job({"status": "started", "name": "plan"})
    job({"status": "finished", "ok": True, "insight_id": "not-stored"})
    assert job.tracker.snapshot().status == "processing"
    job.close(None, "failed")
    progress = job.tracker.snapshot()
    assert progress.status == "failed" and progress.error == "failed" and progress.insight_id is None
    assert [step.status for step in progress.steps] == ["failed"]

    async def resume():
        return [json.loads(s.split("data: ")[1]) async for s in job.stream(1)]

    finished, closed = asyncio.run(resume())
    assert not finished["ok"] and finished["error"] == closed["error"] == progress.error
    assert finished["insight_id"] is None and closed["insight_id"] is None
