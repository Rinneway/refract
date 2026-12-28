"""Public HTTP payloads. Schema export works even without the optional FastAPI dependency."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import ConfigDict, Field, JsonValue, field_validator, model_validator

from .agent import ABLATIONS
from .schemas import ChatTurn, Contract, EventType, ReaderRole, SubjectKind

_ABLATION_NAMES: list[JsonValue] = [name for name in sorted(ABLATIONS)]


class Health(Contract):
    status: Literal["ok"]
    version: str
    language: Literal["ru", "en"]
    llm_configured: bool
    demo: bool
    data_problems: list[str]


class ProfileSummary(Contract):
    profile_id: str
    kind: SubjectKind
    name: str | None
    summary: str


class EventSummary(Contract):
    event_id: str
    title: str
    published_at: datetime
    language: str
    event_type: EventType


class NewsIn(Contract):
    title: str = Field(min_length=3, max_length=300)
    text: str = Field(min_length=20, max_length=20000)
    publisher: str = Field(default="user", min_length=1)
    url: str | None = Field(default=None, min_length=1)
    published_at: datetime | None = Field(default=None, description="Timestamps without an offset use UTC.")
    language: Literal["ru", "en"] | None = None


class InsightRequest(Contract):
    """Give exactly one non-null source, either a stored event ID or inline news."""

    model_config = ConfigDict(
        json_schema_extra={
            "oneOf": [
                {"required": ["event_id"], "properties": {"event_id": {"type": "string"}}},
                {"required": ["news"], "properties": {"news": {"type": "object"}}},
            ]
        }
    )
    profile_id: str = Field(min_length=1)
    event_id: str | None = Field(default=None, min_length=1)
    news: NewsIn | None = None
    role: ReaderRole = ReaderRole.CFO
    language: Literal["ru", "en"] | None = None
    ablation: str = Field(default="full", json_schema_extra={"enum": _ABLATION_NAMES})

    @field_validator("ablation")
    @classmethod
    def known_ablation(cls, value: str) -> str:
        if value not in ABLATIONS:
            raise ValueError(f"unknown ablation, choose one of {sorted(ABLATIONS)}")
        return value

    @model_validator(mode="after")
    def one_source(self) -> InsightRequest:
        if (self.event_id is None) == (self.news is None):
            raise ValueError("provide exactly one of event_id or news")
        return self


class JobOut(Contract):
    job_id: str
    status: Literal["processing"] = "processing"
    insight_id: str | None = None


class ChatIn(Contract):
    question: str = Field(min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class ValidationIssue(Contract):
    loc: list[str | int]
    msg: str
    type: str


class ApiError(Contract):
    code: Literal[
        "unauthorized",
        "not_found",
        "method_not_allowed",
        "demo_unavailable",
        "invalid_request",
        "server_busy",
        "event_store_full",
        "analysis_failed",
        "http_error",
    ]
    detail: str | list[ValidationIssue]


class JobClosed(Contract):
    status: Literal["closed"] = "closed"
    insight_id: str | None
    error: str | None


HTTP_MODELS = (
    Health,
    ProfileSummary,
    EventSummary,
    NewsIn,
    InsightRequest,
    JobOut,
    ChatIn,
    ApiError,
    JobClosed,
)
