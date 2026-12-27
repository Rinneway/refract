import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from refract import __version__
from refract.api import create_app
from refract.api_models import ApiError, JobClosed
from refract.demo import OK, RATE_PLAN, _rate_draft
from refract.facade import Refract
from refract.llm import ScriptedLLM

PAIR = {"profile_id": "demo_building_materials", "event_id": "ev_rate_hold_ru"}
NEWS = {"title": "Sample item", "text": "Synthetic article for the Refract contract test."}


@pytest.fixture
def api(store, settings):
    chat = {"intent": "clarify", "answer": "Ставка сохранена на уровне 14%.", "claims": []}
    llm = ScriptedLLM(
        {
            "plan": [RATE_PLAN],
            "draft_insight": [_rate_draft(False)],
            "verify": [OK],
            "chat_plan": [{"intent": "clarify", "steps": []}],
            "chat": [chat],
        },
        settings,
    )
    return TestClient(create_app(Refract(store, llm=llm, settings=settings)))


def test_read_endpoints(api) -> None:
    health = api.get("/health").json()
    assert health["status"] == "ok" and health["data_problems"] == []
    ids = {p["profile_id"] for p in api.get("/profiles").json()}
    assert "demo_coffee_ip" in ids and api.get("/profiles/demo_coffee_ip").json()["kind"] == "sole_proprietor"
    assert api.get("/events/ev_wheat_en").json()["language"] == "en"
    assert api.get("/profiles/nobody").status_code == 404


def test_insight_sync_trace_markdown_chat(api) -> None:
    r = api.post(
        "/insights?wait=true", json={"profile_id": "demo_building_materials", "event_id": "ev_rate_hold_ru"}
    )
    assert r.status_code == 200
    iid = r.json()["insight_id"]
    assert api.get(f"/insights/{iid}/trace").json()["status"] == "done"
    assert "Позиция Демо-банка" in api.get(f"/insights/{iid}/markdown").text
    answer = api.post(f"/insights/{iid}/chat", json={"question": "Что дальше?"}).json()
    assert answer["answer"].startswith("Ставка")


def test_job_stream(api) -> None:
    job = api.post(
        "/insights", json={"profile_id": "demo_building_materials", "event_id": "ev_rate_hold_ru"}
    ).json()
    with api.stream("GET", f"/jobs/{job['job_id']}/stream") as s:
        body = "".join(s.iter_text())
    assert "event: started" in body and "event: closed" in body
    assert api.get(f"/jobs/{job['job_id']}").json()["status"] == "ready"


def test_token(monkeypatch, store, settings) -> None:
    monkeypatch.setenv("REFRACT_API_TOKEN", "secret")
    c = TestClient(create_app(Refract(store, llm=ScriptedLLM({}, settings), settings=settings)))
    missing = c.get("/profiles")
    assert missing.status_code == 401 and missing.json()["code"] == "unauthorized"
    assert missing.headers["www-authenticate"] == "Bearer"
    assert c.get("/events", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/profiles", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert c.get("/health").status_code == 200
    paths = c.get("/openapi.json").json()["paths"]
    assert "security" not in paths["/health"]["get"]
    for path, methods in paths.items():
        if path != "/health":
            for operation in methods.values():
                assert operation["security"] == [{"HTTPBearer": []}]
                assert "401" in operation["responses"]


def test_progress_shows_step_labels_in_the_run_language_from_the_start(api) -> None:
    job = api.post(
        "/insights",
        json={"profile_id": "demo_building_materials", "event_id": "ev_rate_hold_ru", "language": "en"},
    ).json()
    labels = [s["label"] for s in api.get(f"/jobs/{job['job_id']}").json()["steps"]]
    assert "Profile" in labels and not any("_" in label for label in labels)


def test_openapi_describes_json_and_stream_responses(api) -> None:
    doc = api.get("/openapi.json").json()
    assert doc["info"]["version"] == __version__
    paths = doc["paths"]
    assert "security" not in paths["/insights"]["post"]
    assert "oneOf" in doc["components"]["schemas"]["InsightRequest"]
    for path, model in (("/health", "Health"), ("/profiles", "ProfileSummary"), ("/events", "EventSummary")):
        schema = paths[path]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        assert schema.get("items", schema)["$ref"] == f"#/components/schemas/{model}"
    start = paths["/insights"]["post"]["responses"]
    models = start["200"]["content"]["application/json"]["schema"]["anyOf"]
    assert {r["$ref"] for r in models} == {"#/components/schemas/JobOut", "#/components/schemas/Insight"}
    for status in ("404", "409", "422", "502"):
        assert start[status]["content"]["application/json"]["schema"]["$ref"].endswith("/ApiError")
    stream = paths["/jobs/{job_id}/stream"]["get"]
    assert set(stream["responses"]["200"]["content"]) == {"text/event-stream"}
    assert "204" in stream["responses"]
    assert any(p["name"].lower() == "last-event-id" for p in stream["parameters"])


@pytest.mark.parametrize(
    "body",
    [
        {"profile_id": PAIR["profile_id"]},
        {**PAIR, "news": NEWS},
        {**PAIR, "event_id": "  "},
        {**PAIR, "profile_id": ""},
        {**PAIR, "role": "unknown"},
        {**PAIR, "ablation": "typo"},
        {**PAIR, "lang": "ru"},
        {"profile_id": PAIR["profile_id"], "news": {**NEWS, "text": " " * 35}},
        {"profile_id": PAIR["profile_id"], "news": {**NEWS, "bogus": "value"}},
    ],
)
def test_invalid_requests_do_not_start_jobs_or_echo_articles(api, body) -> None:
    response = api.post("/insights", json=body)
    assert response.status_code == 422
    problem = ApiError.model_validate(response.json())
    assert problem.code == "invalid_request" and isinstance(problem.detail, list)
    assert problem.detail and problem.detail[0].loc[0] == "body"
    assert NEWS["text"] not in response.text
    assert "input" not in response.json()["detail"][0]


def test_invalid_request_is_distinct_from_a_missing_resource(api) -> None:
    assert api.post("/profiles/demo_grain_farm/brief?role=typo").status_code == 422
    assert api.post("/insights/unknown/chat", json={"question": "  "}).status_code == 422
    assert api.post("/events", json={**NEWS, "title": "   "}).status_code == 422
    for path in ("/jobs/missing", "/jobs/missing/stream", "/insights/missing", "/events/missing"):
        response = api.get(path)
        assert response.status_code == 404 and response.json()["code"] == "not_found"
    missing = api.post("/insights", json={**PAIR, "event_id": "not-in-store"})
    assert missing.status_code == 404 and missing.json()["detail"] == "event not found"
    wrong_method = api.put("/profiles")
    assert wrong_method.status_code == 405 and "GET" in wrong_method.headers["allow"]


def test_events_sort_mixed_publication_offsets(api) -> None:
    data = {**NEWS, "published_at": "2030-01-01T10:00:00"}
    newest = api.post("/events", json=data).json()
    older = api.post(
        "/events", json={**data, "title": "Earlier", "published_at": "2030-01-01T11:00:00+03:00"}
    )
    response = api.get("/events?limit=2")
    assert response.status_code == 200
    assert [e["event_id"] for e in response.json()] == [newest["event_id"], older.json()["event_id"]]
    assert newest["published_at"].endswith("Z")


def test_sse_replay_resume_and_closed_cursor(api) -> None:
    response = api.post("/insights", json={**PAIR, "news": None})
    assert response.status_code == 200 and response.json()["status"] == "processing"
    path = f"/jobs/{response.json()['job_id']}/stream"
    stream = api.get(path)
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert api.get(path).text == stream.text
    frames = stream.text.strip().split("\n\n")
    assert [frame.splitlines()[0] for frame in frames] == [f"id: {n}" for n in range(1, len(frames) + 1)]
    final = JobClosed.model_validate_json(frames[-1].split("data: ")[1])
    assert final.insight_id and final.error is None
    assert api.get(f"/insights/{final.insight_id}").status_code == 200
    last = len(frames)
    assert api.get(path, headers={"Last-Event-ID": str(last - 1)}).text.strip() == frames[-1]
    assert api.get(path, headers={"Last-Event-ID": str(last)}).status_code == 204
    for cursor in ("-1", "bad", str(last + 1)):
        response = api.get(path, headers={"Last-Event-ID": cursor})
        assert response.status_code == 422 and response.json()["code"] == "invalid_request"


def test_early_failure_has_one_terminal_state_and_no_exception_text(store, settings, monkeypatch) -> None:
    rf = Refract(store, settings=settings)

    def fail(*args, **kwargs):
        raise RuntimeError("private diagnostic")

    monkeypatch.setattr(rf, "analyze", fail)
    client = TestClient(create_app(rf))
    job = client.post("/insights", json=PAIR).json()
    path = f"/jobs/{job['job_id']}"
    stream = client.get(f"{path}/stream").text
    assert stream.count("event: finished") == stream.count("event: closed") == 1
    closed = json.loads(stream.rsplit("data: ", 1)[1])
    progress = client.get(path).json()
    assert progress["status"] == "failed" and progress["insight_id"] is None
    assert progress["error"] == closed["error"] and "private diagnostic" not in stream
    sync = client.post("/insights?wait=true", json=PAIR)
    assert sync.status_code == 502 and sync.json()["code"] == "analysis_failed"
    assert sync.json()["detail"] == progress["error"]


def test_unvalidated_ablation_never_advertises_an_unreadable_insight(store, settings) -> None:
    draft = _rate_draft(False)
    draft["what_happened"][0]["source_ids"] = ["nonexistent"]
    llm = ScriptedLLM({"plan": [RATE_PLAN], "draft_insight": [draft]}, settings)
    rf = Refract(store, llm=llm, settings=settings)
    client = TestClient(create_app(rf))
    body = {**PAIR, "ablation": "no_self_check"}
    sync = client.post("/insights?wait=true", json=body)
    assert sync.status_code == 502 and sync.json()["code"] == "analysis_failed"
    insight_id = next(iter(rf.runs))
    assert not rf.runs[insight_id].insight.validated
    assert client.get(f"/insights/{insight_id}").status_code == 404
    job = client.post("/insights", json=body).json()
    path = f"/jobs/{job['job_id']}"
    closed = JobClosed.model_validate_json(client.get(path + "/stream").text.rsplit("data: ", 1)[1])
    assert closed.insight_id is None and closed.error == sync.json()["detail"]
    assert client.get(path).json()["status"] == "failed"


def test_demo_job_uses_recorded_role_and_language(settings) -> None:
    client = TestClient(create_app(Refract.demo(settings=settings)))
    job = client.post("/insights", json={"profile_id": "demo_family_saver", "event_id": "ev_rate_hold_ru"})
    path = f"/jobs/{job.json()['job_id']}"
    assert client.get(path).json()["role"] == "individual"
    assert "event: closed" in client.get(f"{path}/stream").text
    unavailable = client.post("/insights", json={"profile_id": "demo_grain_farm", "news": NEWS})
    assert unavailable.status_code == 409 and unavailable.json()["code"] == "demo_unavailable"
    job = client.post("/insights", json={"profile_id": "demo_grain_farm", "event_id": "ev_wheat_en"})
    path = f"/jobs/{job.json()['job_id']}"
    assert "Profile" in [s["label"] for s in client.get(path).json()["steps"]]
    assert "event: closed" in client.get(f"{path}/stream").text
