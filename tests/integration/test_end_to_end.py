"""Сквозной тест: загрузка -> очередь -> пайплайн -> индекс -> поиск.

Transcriber работает на мокнутом WhisperModel, чтобы тест не скачивал веса.
Остальные звенья реальные: TaskManager, Worker, TextChunker, IndexBuilder, SearchEngine.
"""
from __future__ import annotations

import asyncio
from unittest.mock import Mock, patch

import httpx
import pytest

from api.app import create_app
from core.pipeline import Pipeline
from search import IndexBuilder, SearchEngine
from transcription.chunker import TextChunker
from transcription.transcriber import Transcriber
from workers.task_manager import TaskManager


def _segment(text: str, start: float, end: float) -> Mock:
    return Mock(text=text, start=start, end=end)


@pytest.fixture
async def app(tmp_path):
    engine = SearchEngine(semantic=False)

    pipeline = Pipeline()
    with patch("transcription.transcriber.WhisperModel") as model_cls:
        model_cls.return_value.transcribe.return_value = (
            iter([
                _segment("GIL — глобальная блокировка интерпретатора.", 10.0, 20.0),
                _segment("Из-за GIL чистый Python не распараллеливается.", 20.0, 30.0),
            ]),
            Mock(language="ru", language_probability=0.99),
        )
        pipeline.add_step(Transcriber(model_size="base"))

    pipeline.add_step(TextChunker())
    pipeline.add_step(IndexBuilder(engine))

    task_manager = TaskManager(pipeline, num_workers=1)
    app = create_app(
        task_manager=task_manager,
        search_engine=engine,
        upload_dir=tmp_path / "uploads",
    )

    await task_manager.start()
    try:
        yield app
    finally:
        await task_manager.stop()


async def test_upload_transcribe_index_search(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("lecture.mp3", b"audio", "audio/mpeg")}
        r = await client.post("/api/lectures", files=files)
        assert r.status_code == 202
        body = r.json()
        task_id = body["task_id"]
        lecture_id = body["lecture_id"]

        status = None
        for _ in range(100):
            await asyncio.sleep(0.05)
            s = (await client.get(f"/api/tasks/{task_id}")).json()
            status = s["status"]
            if status in ("completed", "failed"):
                break
        assert status == "completed", f"status = {status}"

        r = await client.post("/api/search", json={"lecture_id": lecture_id, "query": "GIL"})
        assert r.status_code == 200
        results = r.json()["results"]
        assert results
        assert any("GIL" in item["text"] for item in results)
