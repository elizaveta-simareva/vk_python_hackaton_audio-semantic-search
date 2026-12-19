"""Общие фикстуры и настройка пути импорта для pytest."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.app import create_app  # noqa: E402
from tests.api_tests.fakes import FakeSearchEngine, FakeTaskManager  # noqa: E402


@pytest.fixture
def task_manager() -> FakeTaskManager:
    return FakeTaskManager()


@pytest.fixture
def search_engine() -> FakeSearchEngine:
    return FakeSearchEngine()


@pytest.fixture
def app(task_manager, search_engine, tmp_path):
    return create_app(
        task_manager=task_manager,
        search_engine=search_engine,
        upload_dir=tmp_path / "uploads",
    )


@pytest.fixture
def small_app(task_manager, search_engine, tmp_path):
    """Приложение с лимитом 10 байт — для проверки кода 413."""
    return create_app(
        task_manager=task_manager,
        search_engine=search_engine,
        upload_dir=tmp_path / "uploads",
        max_upload_bytes=10,
    )


def _make_client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture
def client(app) -> httpx.AsyncClient:
    return _make_client(app)


@pytest.fixture
def small_client(small_app) -> httpx.AsyncClient:
    return _make_client(small_app)


@pytest.fixture
async def uploaded(client):
    files = {"file": ("lecture.mp4", b"fake-video-bytes", "video/mp4")}
    return await client.post("/api/lectures", files=files)
