"""One immutable sequence of progress events per retained job, with independent SSE readers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import AsyncIterator
from typing import Any

from .agent.progress import ProgressTracker
from .api_models import JobClosed

ANALYSIS_FAILED = "The analysis failed. Check the server logs and try again."
NO_INSIGHT = "The agent produced no insight."


class Job:
    def __init__(self, tracker: ProgressTracker) -> None:
        self.tracker = tracker
        self._lock = threading.Lock()
        self._events: list[str] = []
        self._listeners: dict[asyncio.Event, asyncio.AbstractEventLoop] = {}
        self._finished: dict[str, Any] = {}
        self._closed = False

    def __call__(self, event: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            if event["status"] == "finished":
                # Refract stores the insight after the agent emits finished. Delay ready until it is readable.
                self._finished = event
                return
            self.tracker(event)
            self._append(event)

    def _append(self, event: dict[str, Any]) -> None:
        data = json.dumps(event, ensure_ascii=False, default=str)
        self._events.append(f"id: {len(self._events) + 1}\nevent: {event['status']}\ndata: {data}\n\n")
        for signal, loop in self._listeners.items():
            with contextlib.suppress(RuntimeError):  # a disconnected reader can close its loop at any time
                loop.call_soon_threadsafe(signal.set)

    def close(self, insight_id: str | None, error: str | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            error = None if insight_id else error or NO_INSIGHT
            finished = {
                **self._finished,
                "status": "finished",
                "ok": insight_id is not None,
                "insight_id": insight_id,
                "error": error,
            }
            self._finished = {}
            self.tracker(finished)
            self._append(finished)
            self._append(JobClosed(insight_id=insight_id, error=error).model_dump(mode="json"))
            self._closed = True

    def at_end(self, cursor: int) -> bool:
        with self._lock:
            if not 0 <= cursor <= len(self._events):
                raise ValueError("Last-Event-ID is outside this job's event history")
            return self._closed and cursor == len(self._events)

    async def stream(self, cursor: int) -> AsyncIterator[str]:
        signal = asyncio.Event()
        with self._lock:
            self._listeners[signal] = asyncio.get_running_loop()
        try:
            while True:
                with self._lock:
                    batch = self._events[cursor:]
                    closed = self._closed
                    signal.clear()
                for frame in batch:
                    yield frame
                cursor += len(batch)
                if closed:
                    return
                try:
                    await asyncio.wait_for(signal.wait(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            with self._lock:
                self._listeners.pop(signal, None)
