"""Model-bound admission, job retention and one-off articles through the real routes."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from refract.api import create_app
from refract.api_models import ApiError
from refract.facade import Refract

PAIR = {"profile_id": "demo_grain_farm", "event_id": "ev_wheat_en"}
PROFILE = "/profiles/demo_grain_farm"
NEWS = {"title": "Synthetic delivery", "text": "Orders have arrived for the new season."}


def test_profile_preserves_explicit_flags_and_defaults(settings):
    from refract.schemas import Profile

    rf = Refract.demo(settings=settings)
    profile = Profile(profile_id="partial", summary="Synthetic workshop")
    profile.products.deposits = False
    rf.store.add_profile(profile)
    with TestClient(create_app(rf)) as client:
        body = client.get("/profiles/partial").json()
        assert body["kind"] == "company"
        assert body["products"] == {"deposits": False}
        assert body["foreign_trade"] == {}


def blocked_analysis(rf, monkeypatch):
    started, release = threading.Event(), threading.Event()
    real = rf.analyze

    def analyze(*args, **kwargs):
        if not started.is_set():
            started.set()
            assert release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(rf, "analyze", analyze)
    return started, release


@pytest.mark.parametrize("wait", [True, False])
def test_one_budget_for_model_routes_and_reads_still_work(settings, monkeypatch, wait):
    monkeypatch.setenv("REFRACT_API_MAX_CONCURRENT", "1")
    rf = Refract.demo(settings=settings)
    with TestClient(create_app(rf)) as client, ThreadPoolExecutor(1) as pool:
        iid = client.post("/insights?wait=true", json=PAIR).json()["insight_id"]
        started, release = blocked_analysis(rf, monkeypatch)
        request = pool.submit(client.post, "/insights", params={"wait": wait}, json=PAIR)
        try:
            assert started.wait(5)
            if not wait:
                job = request.result(timeout=3).json()["job_id"]
                assert client.get(f"/jobs/{job}").json()["status"] == "processing"
            for response in (
                client.post("/insights", json=PAIR),
                client.post("/insights?wait=true", json=PAIR),
                client.get(PROFILE + "/feed"),
                client.post(PROFILE + "/brief"),
                client.post(f"/insights/{iid}/chat", json={"question": "Why?"}),
            ):
                assert response.status_code == 503
                assert ApiError.model_validate(response.json()).code == "server_busy"
                assert int(response.headers["Retry-After"]) > 0
            assert client.get("/health").status_code == 200
            assert client.get(PROFILE + "/feed?tag=false").status_code == 200
            assert client.get(f"/insights/{iid}").status_code == 200
            assert client.post("/insights", json={}).status_code == 422
        finally:
            release.set()
        assert request.result(timeout=5).status_code == 200
        if not wait:
            assert "event: closed" in client.get(f"/jobs/{job}/stream").text
        assert client.post("/insights?wait=true", json=PAIR).status_code == 200


def test_history_evicts_by_completion_and_never_while_active(settings, monkeypatch):
    monkeypatch.setenv("REFRACT_API_MAX_CONCURRENT", "2")
    monkeypatch.setenv("REFRACT_API_KEEP_JOBS", "1")
    rf = Refract.demo(settings=settings)
    started, release = blocked_analysis(rf, monkeypatch)
    with TestClient(create_app(rf)) as client:

        def submit():
            return "/jobs/" + client.post("/insights", json=PAIR).json()["job_id"]

        first = submit()
        try:
            assert started.wait(5)
            second = submit()
            assert "event: closed" in client.get(second + "/stream").text
            third = submit()
            assert "event: closed" in client.get(third + "/stream").text
            assert client.get(second).status_code == 404
            assert client.get(first).json()["status"] == "processing"
        finally:
            release.set()
        assert "event: closed" in client.get(first + "/stream").text
        assert client.get(first).json()["status"] == "ready"
        assert client.get(third).status_code == 404


def test_worker_start_failure_frees_capacity(settings, monkeypatch):
    monkeypatch.setenv("REFRACT_API_MAX_CONCURRENT", "1")
    with TestClient(create_app(Refract.demo(settings=settings))) as client:
        assert client.get("/health").status_code == 200
        original = threading.Thread.start

        def fail_worker(thread):
            if type(thread) is threading.Thread:
                raise RuntimeError("no worker available")
            return original(thread)

        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", fail_worker)
            response = client.post("/insights", json=PAIR)
            assert response.status_code == 503 and "job_id" not in response.json()
        assert client.post("/insights?wait=true", json=PAIR).status_code == 200


def test_event_budget_counts_only_unique_posts_and_keeps_original_metadata(settings, monkeypatch):
    monkeypatch.setenv("REFRACT_API_MAX_EVENTS", "1")
    client = TestClient(create_app(Refract.demo(settings=settings)))
    first = client.post("/events", json=NEWS).json()
    again = client.post("/events", json={**NEWS, "publisher": "Other"}).json()
    assert first == again
    full = client.post("/events", json={**NEWS, "title": "Another article"})
    assert full.status_code == 409 and full.json()["code"] == "event_store_full"
    assert client.get("/events/" + first["event_id"]).json() == first
    assert client.get("/events/ev_wheat_en").status_code == 200


@pytest.mark.parametrize(
    ("key", "value"), [("MAX_CONCURRENT", "0"), ("KEEP_JOBS", "-1"), ("MAX_EVENTS", "many")]
)
def test_invalid_limits_fail_at_startup(monkeypatch, key, value):
    monkeypatch.setenv("REFRACT_API_" + key, value)
    with pytest.raises(ValueError, match=key):
        create_app()


def test_openapi_explains_retry_and_full_store(settings):
    paths = create_app(Refract.demo(settings=settings)).openapi()["paths"]
    responses = paths["/insights"]["post"]["responses"]
    assert "Retry-After" in responses["503"]["headers"]
    assert paths["/events"]["post"]["responses"]["409"]["description"] == "event_store_full"
