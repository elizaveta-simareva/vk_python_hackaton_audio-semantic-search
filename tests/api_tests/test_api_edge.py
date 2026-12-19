"""Пограничные тесты REST API."""
from __future__ import annotations

import asyncio

from tests.api_tests.fakes import make_result


# --- валидация входных данных (422) ---

async def test_search_rejects_empty_query(client):
    r = await client.post("/api/search", json={"lecture_id": "L1", "query": ""})
    assert r.status_code == 422


async def test_search_rejects_missing_lecture_id(client):
    r = await client.post("/api/search", json={"query": "GIL"})
    assert r.status_code == 422


async def test_search_rejects_whitespace_only_fields(client):
    for payload in (
        {"lecture_id": "L1", "query": "   "},
        {"lecture_id": "   ", "query": "GIL"},
    ):
        r = await client.post("/api/search", json=payload)
        assert r.status_code == 422, payload


async def test_search_rejects_bad_top_k(client):
    for top_k in (0, 21):
        r = await client.post(
            "/api/search", json={"lecture_id": "L1", "query": "GIL", "top_k": top_k}
        )
        assert r.status_code == 422


async def test_upload_requires_file(client):
    r = await client.post("/api/lectures")
    assert r.status_code == 422


# --- лимит размера файла (413) ---

async def test_upload_too_large(small_client):
    files = {"file": ("big.mp4", b"x" * 100, "video/mp4")}
    r = await small_client.post("/api/lectures", files=files)
    assert r.status_code == 413


# --- поиск ---

async def test_search_empty_results(client, search_engine):
    search_engine.index("L1", [])
    r = await client.post("/api/search", json={"lecture_id": "L1", "query": "xyz"})
    assert r.status_code == 200
    assert r.json()["results"] == []


async def test_search_respects_top_k(client, search_engine):
    search_engine.index(
        "L1",
        [make_result(f"цитата {i}", i * 10.0, i * 10.0 + 5.0) for i in range(3)],
    )
    r = await client.post("/api/search", json={"lecture_id": "L1", "query": "x", "top_k": 2})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 2


# --- стриминг статуса ---

async def test_stream_unknown_task(client):
    async with client.stream("GET", "/api/tasks/no-such-task/stream") as resp:
        assert resp.status_code == 404


async def test_stream_emits_pending_then_completed(client, uploaded, task_manager):
    task_id = uploaded.json()["task_id"]

    # Статус меняется на completed уже во время открытого стрима.
    async def finish_later():
        await asyncio.sleep(0.1)
        task_manager.complete(task_id)

    asyncio.create_task(finish_later())

    async with client.stream("GET", f"/api/tasks/{task_id}/stream") as resp:
        assert resp.status_code == 200
        text = "".join([chunk async for chunk in resp.aiter_text()])

    assert "pending" in text
    assert "completed" in text


# --- передача ошибки пользователю (Task.error) ---

async def test_status_exposes_error(client, uploaded, task_manager):
    task_id = uploaded.json()["task_id"]
    task_manager.fail(task_id, "Не удалось распознать аудио")

    r = await client.get(f"/api/tasks/{task_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "failed"
    assert body["error"] == "Не удалось распознать аудио"


async def test_stream_includes_error(client, uploaded, task_manager):
    task_id = uploaded.json()["task_id"]
    task_manager.fail(task_id, "boom")

    async with client.stream("GET", f"/api/tasks/{task_id}/stream") as resp:
        assert resp.status_code == 200
        text = "".join([chunk async for chunk in resp.aiter_text()])
    assert "failed" in text
    assert "boom" in text
