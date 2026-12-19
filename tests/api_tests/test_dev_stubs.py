"""Полный dev-сценарий на реальном SearchEngine (BM25) без внешних модулей."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from api.app import create_app
from api.dev_stubs import DevTaskManager
from search import SearchEngine


@pytest.fixture
def dev_app(tmp_path):
    engine = SearchEngine(semantic=False)
    task_manager = DevTaskManager(engine, processing_delay=0.0)
    return create_app(
        task_manager=task_manager,
        search_engine=engine,
        upload_dir=tmp_path / "uploads",
    )


async def test_dev_flow_upload_to_search(dev_app):
    transport = httpx.ASGITransport(app=dev_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("lecture.mp4", b"demo-video", "video/mp4")}
        r = await client.post("/api/lectures", files=files)
        assert r.status_code == 202
        body = r.json()
        task_id = body["task_id"]
        lecture_id = body["lecture_id"]
        assert body["status"] == "pending"

        status = None
        for _ in range(50):
            await asyncio.sleep(0.02)
            s = (await client.get(f"/api/tasks/{task_id}")).json()
            status = s["status"]
            if status == "completed":
                break
        assert status == "completed"

        r = await client.post("/api/search", json={"lecture_id": lecture_id, "query": "GIL"})
        assert r.status_code == 200
        results = r.json()["results"]
        assert results
        assert any("GIL" in item["text"] for item in results)
