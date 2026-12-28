"""Per-process admission control for REST requests that may use a model."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from .api_jobs import ANALYSIS_FAILED, Job
from .recent import Recent

log = logging.getLogger(__name__)


def positive_limit(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 9 or int(raw) < 1:
        raise ValueError(f"{name} must be a positive integer of at most 9 digits")
    return int(raw)


class Busy(Exception):
    """No slot was available. No request has been queued."""


class AnalysisPool:
    """Reserve before starting work. Only completed jobs compete for history space."""

    def __init__(self, concurrency: int, keep_jobs: int) -> None:
        self._slots = threading.BoundedSemaphore(concurrency)
        self._lock = threading.Lock()
        self._active: dict[str, Job] = {}
        self._completed: Recent[str, Job] = Recent(keep_jobs)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._active.get(job_id) or self._completed.get(job_id)

    def _acquire(self) -> None:
        if not self._slots.acquire(blocking=False):
            raise Busy

    @contextmanager
    def slot(self) -> Iterator[None]:
        self._acquire()
        try:
            yield
        finally:
            self._slots.release()

    def submit(self, job: Job, work: Callable[[], str | None]) -> str:
        job_id = uuid.uuid4().hex[:12]

        def run() -> None:
            insight_id, error = None, ANALYSIS_FAILED
            try:
                insight_id = work()
                error = None
            except Exception as exc:  # noqa: BLE001 — publish a terminal state for any worker failure
                log.error("Analysis job %s failed (%s)", job_id, type(exc).__name__)
            finally:
                with self._lock:
                    self._completed[job_id] = self._active.pop(job_id)
                    self._slots.release()
                    job.close(insight_id, error)

        self._acquire()
        try:
            with self._lock:
                self._active[job_id] = job
            threading.Thread(target=run, daemon=True).start()
        except BaseException:
            with self._lock:
                self._active.pop(job_id, None)
            self._slots.release()
            raise
        return job_id
