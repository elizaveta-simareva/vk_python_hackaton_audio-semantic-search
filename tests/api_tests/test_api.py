"""Smoke-тесты REST API."""
from __future__ import annotations

from tests.api_tests.fakes import make_result


async def test_health(client):
    r = await client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


async def test_upload_returns_ids(client, uploaded):
    assert uploaded.status_code == 202
    body = uploaded.json()
    assert body["task_id"]
    assert body["lecture_id"]
    assert body["status"] == "pending"


async def test_upload_rejects_bad_extension(client):
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    r = await client.post("/api/lectures", files=files)
    assert r.status_code == 415


async def test_status_flow(client, uploaded, task_manager):
    task_id = uploaded.json()["task_id"]

    r = await client.get(f"/api/tasks/{task_id}")
    assert r.status_code == 200
    assert r.json() == {"task_id": task_id, "status": "pending", "error": None}

    task_manager.complete(task_id)
    r = await client.get(f"/api/tasks/{task_id}")
    assert r.json() == {"task_id": task_id, "status": "completed", "error": None}


async def test_status_unknown(client):
    r = await client.get("/api/tasks/no-such-task")
    assert r.status_code == 404


async def test_search_returns_results(client, search_engine):
    search_engine.index(
        "L1",
        [make_result(text="GIL — это глобальная блокировка...", start=10.0, end=14.0)],
    )
    r = await client.post("/api/search", json={"lecture_id": "L1", "query": "GIL"})
    assert r.status_code == 200
    body = r.json()
    assert body["lecture_id"] == "L1"
    results = body["results"]
    assert len(results) == 1
    assert results[0]["text"] == "GIL — это глобальная блокировка..."
    assert results[0]["start"] == 10.0
    assert results[0]["end"] == 14.0


async def test_search_missing_index(client):
    r = await client.post("/api/search", json={"lecture_id": "NOPE", "query": "GIL"})
    assert r.status_code == 404


async def test_stream_status(client, uploaded, task_manager):
    task_id = uploaded.json()["task_id"]
    task_manager.complete(task_id)

    async with client.stream("GET", f"/api/tasks/{task_id}/stream") as resp:
        assert resp.status_code == 200
        text = "".join([chunk async for chunk in resp.aiter_text()])
    assert "completed" in text
