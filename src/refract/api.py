"""REST API with live progress over Server-Sent Events. Install with `pip install 'refract-agent[api]'`.

    refract serve --port 15342            # docs at http://127.0.0.1:15342/docs

| Method | Path | What it does |
| --- | --- | --- |
| GET | /health | version, language, whether an LLM key is configured |
| GET | /profiles, /profiles/{id} | subjects in the store |
| GET | /events, /events/{id} | news events in the store |
| POST | /events | add a news item from text |
| POST | /insights | start the agent → job id (`?wait=true` returns the insight) |
| GET | /jobs/{job_id} | progress snapshot |
| GET | /jobs/{job_id}/stream | progress as SSE until the insight is ready |
| GET | /insights/{id}, /insights/{id}/trace, /insights/{id}/markdown | the result |
| POST | /insights/{id}/chat | follow-up question |

Set `REFRACT_API_TOKEN` to require `Authorization: Bearer <token>` on application routes.
`/health` and the FastAPI documentation routes stay public.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
import uuid
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .agent import ablation
from .agent.progress import InsightProgress, ProgressTracker
from .api_jobs import ANALYSIS_FAILED, NO_INSIGHT, Job
from .api_models import (
    ApiError,
    ChatIn,
    EventSummary,
    Health,
    InsightRequest,
    JobOut,
    NewsIn,
    ProfileSummary,
    ValidationIssue,
)
from .demo import DemoError
from .facade import Refract, news_from_text
from .llm import LLMError
from .recent import Recent
from .render import insight_markdown
from .schemas import Brief, ChatResponse, Feed, Insight, NewsEvent, Profile, ReaderRole, Trace

log = logging.getLogger(__name__)

ERRORS = {
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    409: "demo_unavailable",
    422: "invalid_request",
    502: "analysis_failed",
}


def _responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    return {status: {"model": ApiError, "description": ERRORS[status]} for status in statuses}


def _error(status: int, detail: str | list[ValidationIssue], headers=None) -> JSONResponse:
    body = ApiError.model_validate({"code": ERRORS.get(status, "http_error"), "detail": detail})
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=headers)


def create_app(rf: Refract | None = None) -> FastAPI:
    app = FastAPI(
        title="Refract API", version=__version__, description="Grounded, personalised insights from news."
    )
    init_lock = threading.Lock()
    jobs: Recent[str, Job] = Recent(1000)
    token = os.getenv("REFRACT_API_TOKEN")

    def get_rf() -> Refract:
        nonlocal rf
        with init_lock:
            if rf is None:
                rf = Refract.from_dir()
            return rf

    @app.exception_handler(StarletteHTTPException)
    def http_error(_request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail), exc.headers)

    @app.exception_handler(RequestValidationError)
    def validation_error(_request, exc: RequestValidationError) -> JSONResponse:
        # The default response can echo the entire inline article, chat or request headers.
        issues = [ValidationIssue(loc=e["loc"], msg=e["msg"], type=e["type"]) for e in exc.errors()]
        return _error(422, issues)

    @app.exception_handler(DemoError)
    def demo_error(_request, exc: DemoError) -> JSONResponse:  # demo mode cannot do it: say what it can
        return _error(409, str(exc))

    @app.exception_handler(LLMError)
    def model_error(_request, exc: LLMError) -> JSONResponse:
        log.error("Model request failed (%s)", type(exc).__name__)
        return _error(502, ANALYSIS_FAILED)

    def auth(
        credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False)),
    ) -> None:
        if token and (
            not credentials or not hmac.compare_digest(credentials.credentials.encode(), token.encode())
        ):
            raise HTTPException(401, "invalid or missing token", headers={"WWW-Authenticate": "Bearer"})

    routes = APIRouter(
        dependencies=[Depends(auth)] if token else [], responses=_responses(401) if token else {}
    )

    @app.get("/health", response_model=Health)
    def health() -> Health:
        r = get_rf()
        return Health(
            status="ok",
            version=__version__,
            language=r.settings.language,
            llm_configured=bool(r.settings.api_key),
            demo=r.is_demo,
            data_problems=r.store.problems,
        )

    @routes.get("/profiles")
    def profiles() -> list[ProfileSummary]:
        return [
            ProfileSummary.model_validate(p, from_attributes=True) for p in get_rf().store.profiles.values()
        ]

    @routes.get("/profiles/{profile_id}", responses=_responses(404, 422))
    def profile(profile_id: str) -> Profile:
        p = get_rf().store.profiles.get(profile_id)
        if not p:
            raise HTTPException(404, "profile not found")
        return p

    @routes.get("/profiles/{profile_id}/feed", responses=_responses(404, 422, 502))
    def feed(
        profile_id: str,
        top: int = Query(10, ge=1, le=200),
        since: datetime | None = None,
        tag: bool = Query(True, description="tag news without factors with the model first"),
        all: bool = Query(False, description="also news with nothing in common with the subject"),
        language: Literal["ru", "en"] | None = None,
    ) -> Feed:
        """Stored news ranked for the subject by code, strongest links first."""
        r = get_rf()
        if profile_id not in r.store.profiles:
            raise HTTPException(404, "profile not found")
        return r.feed(profile_id, top=top, since=since, tag=tag, include_unrelated=all, language=language)

    @routes.post("/profiles/{profile_id}/brief", responses=_responses(404, 422, 502))
    def brief(
        profile_id: str,
        top: int = Query(3, ge=1, le=10),
        since: datetime | None = None,
        role: ReaderRole | None = None,
        language: Literal["ru", "en"] | None = None,
    ) -> Brief:
        """The strongest direct news for the subject, each explained by the agent, in one brief. Synchronous: one
        agent run per item."""
        r = get_rf()
        if profile_id not in r.store.profiles:
            raise HTTPException(404, "profile not found")
        return r.brief(profile_id, top=top, since=since, role=role.value if role else None, language=language)

    @routes.get("/events", responses=_responses(422))
    def events(limit: int = Query(50, ge=1, le=500)) -> list[EventSummary]:
        evs = sorted(get_rf().store.events.values(), key=lambda e: e.published_at, reverse=True)[:limit]
        return [EventSummary.model_validate(e, from_attributes=True) for e in evs]

    @routes.get("/events/{event_id}", responses=_responses(404, 422))
    def event(event_id: str) -> NewsEvent:
        e = get_rf().store.events.get(event_id)
        if not e:
            raise HTTPException(404, "event not found")
        return e

    @routes.post("/events", responses=_responses(422))
    def add_event(news: NewsIn) -> NewsEvent:
        e = news_from_text(**news.model_dump())
        get_rf().store.add_event(e)
        return e

    @routes.post("/insights", responses=_responses(404, 409, 422, 502))
    def start(req: InsightRequest, wait: bool = False) -> JobOut | Insight:
        """Return a processing job by default. With `wait=true` return the completed insight instead."""
        r = get_rf()
        if req.profile_id not in r.store.profiles:
            raise HTTPException(404, "profile not found")
        if req.news is not None:
            ev = news_from_text(**req.news.model_dump())
        elif req.event_id and req.event_id in r.store.events:
            ev = r.store.events[req.event_id]
        else:
            raise HTTPException(404, "event not found")
        cfg = ablation(req.ablation, r.config)
        lang, role = req.language or cfg.language, req.role.value
        if r.replay is not None:
            if req.news is not None:
                raise DemoError("demo mode replays stored demo events only; a pasted news text needs a model")
            rec = r.replay.find(req.profile_id, ev.event_id, role, lang)
            lang, role = rec.language, rec.role

        def analyze(job: Job | None = None) -> Insight | None:
            run = r.analyze(req.profile_id, ev, role=role, language=lang, config=cfg, on_progress=job)
            if not run.insight or not run.insight.validated:
                # Ablation experiments can retain invalid drafts locally for scoring.
                log.warning("No validated insight for trace %s", run.trace.trace_id)
                return None
            return run.insight

        if wait:
            try:
                result = analyze()
            except Exception as exc:
                log.error("Synchronous analysis failed (%s)", type(exc).__name__)
                raise HTTPException(502, ANALYSIS_FAILED) from exc
            if result is None:
                raise HTTPException(502, NO_INSIGHT)
            return result

        job_id = uuid.uuid4().hex[:12]
        job = Job(
            ProgressTracker(ev.event_id, req.profile_id, role, lang=lang, institution=r.settings.institution)
        )
        jobs[job_id] = job

        def work() -> None:
            try:
                result = analyze(job)
            except Exception as exc:  # noqa: BLE001 — every worker must publish a terminal state
                log.error("Analysis job %s failed (%s)", job_id, type(exc).__name__)
                job.close(None, ANALYSIS_FAILED)
            else:
                job.close(result.insight_id if result else None)

        threading.Thread(target=work, daemon=True).start()
        return JobOut(job_id=job_id)

    def _job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return job

    @routes.get("/jobs/{job_id}", responses=_responses(404, 422))
    def progress(job_id: str) -> InsightProgress:
        return _job(job_id).tracker.snapshot()

    @routes.get(
        "/jobs/{job_id}/stream",
        response_class=StreamingResponse,
        responses={
            200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}},
            204: {"description": "The client has already received the closed event"},
            **_responses(404, 422),
        },
    )
    def stream(job_id: str, last_event_id: int = Header(default=0, ge=0)) -> Response:
        """Read all events or resume after Last-Event-ID. Each reader receives its own copy."""
        job = _job(job_id)
        try:
            if job.at_end(last_event_id):
                return Response(status_code=204)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return StreamingResponse(
            job.stream(last_event_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def _run(insight_id: str):
        run = get_rf().runs.get(insight_id)
        if not run or not run.insight or not run.insight.validated:
            raise HTTPException(404, "insight not found")
        return run

    @routes.get("/insights/{insight_id}", responses=_responses(404, 422))
    def insight(insight_id: str) -> Insight:
        return _run(insight_id).insight

    @routes.get("/insights/{insight_id}/trace", responses=_responses(404, 422))
    def trace(insight_id: str) -> Trace:
        return _run(insight_id).trace

    @routes.get(
        "/insights/{insight_id}/markdown", response_class=PlainTextResponse, responses=_responses(404, 422)
    )
    def markdown(insight_id: str) -> str:
        return insight_markdown(_run(insight_id).insight, get_rf().settings.institution)

    @routes.post("/insights/{insight_id}/chat", responses=_responses(404, 409, 422, 502))
    def chat(insight_id: str, body: ChatIn) -> ChatResponse:
        _run(insight_id)
        try:
            return get_rf().chat(insight_id, body.question, body.history).response
        except KeyError as exc:
            if exc.args != (insight_id,):
                raise
            raise HTTPException(404, "insight not found") from exc

    app.include_router(routes)
    return app


def serve(host: str = "127.0.0.1", port: int = 8000, rf: Refract | None = None) -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(create_app(rf), host=host, port=port)
